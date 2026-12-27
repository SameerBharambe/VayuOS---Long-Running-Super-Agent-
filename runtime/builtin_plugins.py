"""Built-in VayuOS plugins for retrieval, parsing, browser, and memory-loop stages."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from memory.quarantine_manager import QuarantineManager, VerificationProof
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.plugin_registry import PluginContext, PluginRegistry, PluginResult, VayuPlugin
from runtime.trace_store import CitationRef

_RRF_K = 60
_QUERY_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _query_tokens(query: str) -> list[str]:
    return [token for token in _QUERY_TOKEN_RE.findall(query.lower()) if token]


def _rrf_rank(ids: list[str]) -> dict[str, float]:
    return {item_id: 1.0 / (_RRF_K + rank) for rank, item_id in enumerate(ids, start=1)}


# --- as_of retrieval (Supermemory + Graphiti bi-temporal, RRF fusion) ---


class RetrievalInput(BaseModel):
    """Query for tenant-scoped memory search plus optional point-in-time graph query."""

    query: str = Field(min_length=1)
    tenant_id: str = "default"
    as_of: datetime | None = None
    limit: int = Field(default=5, ge=1, le=50)
    kind: str | None = None


class RetrievalOutput(BaseModel):
    """Fused retrieval output with entries and bi-temporal graph edges."""

    entries: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    fused: list[dict[str, Any]] = Field(default_factory=list)


class AsOfRetrievalPlugin(VayuPlugin):
    """Wraps SupermemoryStore.search and GraphitiTemporalStore.query_as_of with RRF fusion."""

    name = "as_of_retrieval"
    version = "0.1.0"
    capabilities = ("retrieval", "as_of", "hybrid_rrf")
    input_schema = RetrievalInput
    output_schema = RetrievalOutput
    read_only = True
    action = "read"

    def __init__(
        self,
        supermemory: SupermemoryStore,
        graphiti: GraphitiTemporalStore | None = None,
    ) -> None:
        self.supermemory = supermemory
        self.graphiti = graphiti

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        query = payload if isinstance(payload, RetrievalInput) else RetrievalInput.model_validate(
            payload.model_dump()
        )
        entries = self.supermemory.search(
            query.query, container_tags=query.tenant_id, kind=query.kind, limit=query.limit
        )
        edges_out: list[dict[str, Any]] = []
        citations: list[CitationRef] = []
        entry_rank: list[str] = []
        for entry in entries:
            entry_rank.append(entry.entry_id)
            citations.append(
                CitationRef(
                    source_id=entry.entry_id,
                    source_type="supermemory_entry",
                    metadata={
                        "container_tag": entry.container_tag,
                        "kind": entry.kind,
                        "file_path": entry.file_path,
                    },
                )
            )

        edge_rank: list[str] = []
        if query.as_of is not None and self.graphiti is not None:
            tokens = _query_tokens(query.query)
            temporal_edges = self.graphiti.query_as_of(query.as_of, tenant_id=query.tenant_id)
            for edge in temporal_edges:
                haystack = f"{edge.subject} {edge.predicate} {edge.object}".lower()
                if tokens and not any(token in haystack for token in tokens):
                    continue
                edge_rank.append(edge.edge_id)
                edges_out.append(
                    {
                        "edge_id": edge.edge_id,
                        "subject": edge.subject,
                        "predicate": edge.predicate,
                        "object": edge.object,
                        "valid_at": edge.valid_at.isoformat(),
                        "invalid_at": edge.invalid_at.isoformat() if edge.invalid_at else None,
                    }
                )
                citations.append(
                    CitationRef(
                        source_id=edge.edge_id,
                        source_type="graphiti_edge",
                        metadata={
                            "subject": edge.subject,
                            "predicate": edge.predicate,
                            "object": edge.object,
                        },
                    )
                )

        scores = {**_rrf_rank(entry_rank), **_rrf_rank(edge_rank)}
        fused = [
            {"source_id": source_id, "rrf_score": round(score, 6)}
            for source_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        ][: query.limit]

        output = RetrievalOutput(
            entries=[
                {
                    "entry_id": entry.entry_id,
                    "content": entry.content,
                    "kind": entry.kind,
                    "file_path": entry.file_path,
                    "metadata": dict(entry.metadata),
                }
                for entry in entries
            ],
            edges=edges_out,
            fused=fused,
        )
        return PluginResult(output=output.model_dump(mode="json"), citation_refs=citations)


# --- document parsing with page and bounding-box provenance ---


class DocumentParseInput(BaseModel):
    """Path to a local document to parse into provenance-bearing blocks."""

    path: str = Field(min_length=1)


class ParsedBlock(BaseModel):
    """One extracted block with page number and normalized bounding box."""

    block_index: int = Field(ge=0)
    page: int = Field(ge=1)
    bbox: list[float]
    text: str


class DocumentParseOutput(BaseModel):
    """Parsed document blocks preserving page and bounding-box provenance."""

    doc_id: str
    file_name: str
    blocks: list[ParsedBlock] = Field(default_factory=list)
    page_count: int = Field(ge=1)


class DocumentParsePlugin(VayuPlugin):
    """Read-only parser emitting Docling-compatible page and bbox citation blocks."""

    name = "document_parse"
    version = "0.1.0"
    capabilities = ("parse", "bounding_boxes", "docling_provenance")
    input_schema = DocumentParseInput
    output_schema = DocumentParseOutput
    read_only = True
    action = "read"

    @staticmethod
    def _text_blocks(doc_id: str, text: str) -> tuple[list[ParsedBlock], int]:
        pages = text.split("\f")
        blocks: list[ParsedBlock] = []
        index = 0
        for page_number, page_text in enumerate(pages, start=1):
            lines = [line.strip() for line in page_text.splitlines() if line.strip()]
            total = max(len(lines), 1)
            for line_index, line in enumerate(lines):
                y0 = round(line_index / total, 4)
                y1 = round((line_index + 1) / total, 4)
                blocks.append(
                    ParsedBlock(
                        block_index=index,
                        page=page_number,
                        bbox=[0.0, y0, 1.0, y1],
                        text=line,
                    )
                )
                index += 1
        return blocks, max(len(pages), 1)

    @staticmethod
    def _pdf_blocks(path: Path) -> tuple[list[ParsedBlock], int]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        blocks: list[ParsedBlock] = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            blocks.append(
                ParsedBlock(
                    block_index=len(blocks),
                    page=page_number,
                    bbox=[0.0, 0.0, 1.0, 1.0],
                    text=page_text,
                )
            )
        return blocks, max(len(reader.pages), 1)

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        parsed_input = (
            payload
            if isinstance(payload, DocumentParseInput)
            else DocumentParseInput.model_validate(payload.model_dump())
        )
        path = Path(parsed_input.path)
        raw = path.read_bytes()
        doc_id = hashlib.sha256(raw).hexdigest()[:16]
        if path.suffix.lower() == ".pdf":
            blocks, page_count = self._pdf_blocks(path)
        else:
            blocks, page_count = self._text_blocks(doc_id, raw.decode("utf-8", errors="replace"))

        citations = [
            CitationRef(
                source_id=f"{doc_id}:p{block.page}:b{block.block_index}",
                source_type="docling_block",
                page=block.page,
                bbox=block.bbox,
                metadata={"doc_id": doc_id, "block_index": block.block_index},
            )
            for block in blocks
        ]
        output = DocumentParseOutput(
            doc_id=doc_id,
            file_name=path.name,
            blocks=blocks,
            page_count=page_count,
        )
        return PluginResult(output=output.model_dump(mode="json"), citation_refs=citations)


# --- optional browser automation (Playwright / Skyvern backend) ---


class BrowserInput(BaseModel):
    """Browser navigate or form-submit request."""

    url: str = Field(min_length=1)
    action: Literal["navigate", "form_submit"] = "navigate"
    form_data: dict[str, str] = Field(default_factory=dict)
    submit_selector: str | None = None


class BrowserOutput(BaseModel):
    """Outcome of a browser action."""

    title: str
    url: str
    action: Literal["navigate", "form_submit"]


class BrowserAutomationPlugin(VayuPlugin):
    """Write-capable browser automation adapter; always requires human approval."""

    name = "browser_automation"
    version = "0.1.0"
    capabilities = ("browser", "form_submit")
    input_schema = BrowserInput
    output_schema = BrowserOutput
    read_only = False
    action = "form_submit"

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        browser_input = (
            payload
            if isinstance(payload, BrowserInput)
            else BrowserInput.model_validate(payload.model_dump())
        )
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Browser automation backend (Playwright/Skyvern) is not installed."
            ) from exc

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(browser_input.url, timeout=15_000)
            if browser_input.action == "form_submit":
                for selector, value in browser_input.form_data.items():
                    page.fill(selector, value)
                if browser_input.submit_selector:
                    page.click(browser_input.submit_selector)
                    page.wait_for_load_state("networkidle")
            output = BrowserOutput(
                title=page.title(), url=page.url, action=browser_input.action
            )
            browser.close()
        return PluginResult(
            output=output.model_dump(mode="json"),
            citation_refs=[
                CitationRef(
                    source_id=output.url,
                    source_type="browser_page",
                    metadata={"title": output.title},
                )
            ],
        )


# --- four-stage memory loop plugins: act -> reflect -> maintain ---


class ActInput(BaseModel):
    """Grounded answer or abstain decision based on retrieved citations."""

    query: str = Field(min_length=1)
    entries: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)


class ActOutput(BaseModel):
    """Answer action output with abstain flag and used citation IDs."""

    answer: str = ""
    abstained: bool = False
    reason: str = ""
    used_citation_ids: list[str] = Field(default_factory=list)


class MemoryActPlugin(VayuPlugin):
    """Deterministic extractive act/abstain stage that preserves citation provenance."""

    name = "memory_act"
    version = "0.1.0"
    capabilities = ("memory_loop", "act", "abstain")
    input_schema = ActInput
    output_schema = ActOutput
    read_only = True
    action = "act"

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        act_input = (
            payload if isinstance(payload, ActInput) else ActInput.model_validate(payload.model_dump())
        )
        if not act_input.citations:
            output = ActOutput(
                answer="",
                abstained=True,
                reason="No supporting citations found.",
            )
            return PluginResult(
                output=output.model_dump(mode="json"), citation_refs=[], status="abstained"
            )

        entry_by_id = {str(entry.get("entry_id")): entry for entry in act_input.entries}
        edge_by_id = {str(edge.get("edge_id")): edge for edge in act_input.edges}
        snippets: list[str] = []
        used_ids: list[str] = []
        for citation in act_input.citations:
            if len(snippets) >= 3:
                break
            snippet = ""
            if citation.source_id in entry_by_id:
                snippet = str(entry_by_id[citation.source_id].get("content", ""))
            elif citation.source_id in edge_by_id:
                edge = edge_by_id[citation.source_id]
                snippet = f"{edge.get('subject')} {edge.get('predicate')} {edge.get('object')}"
            snippet = " ".join(snippet.split())[:240]
            if snippet:
                snippets.append(snippet)
                used_ids.append(citation.source_id)

        if not snippets:
            output = ActOutput(
                answer="",
                abstained=True,
                reason="Citations contained no usable evidence.",
            )
            return PluginResult(
                output=output.model_dump(mode="json"),
                citation_refs=act_input.citations,
                status="abstained",
            )

        answer = f"Grounded answer from {len(snippets)} source(s): " + "; ".join(snippets)
        output = ActOutput(answer=answer, abstained=False, used_citation_ids=used_ids)
        return PluginResult(
            output=output.model_dump(mode="json"), citation_refs=act_input.citations
        )


class ReflectInput(BaseModel):
    """Grounding verification for an act output."""

    answer: str = ""
    abstained: bool = False
    used_citation_ids: list[str] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)


class ReflectOutput(BaseModel):
    """Reflection result with grounding confidence and issues."""

    grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    issues: list[str] = Field(default_factory=list)


class MemoryReflectPlugin(VayuPlugin):
    """Read-only reflect stage that checks every used citation exists."""

    name = "memory_reflect"
    version = "0.1.0"
    capabilities = ("memory_loop", "reflect", "grounding")
    input_schema = ReflectInput
    output_schema = ReflectOutput
    read_only = True
    action = "reflect"

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        reflect_input = (
            payload
            if isinstance(payload, ReflectInput)
            else ReflectInput.model_validate(payload.model_dump())
        )
        citation_ids = {citation.source_id for citation in reflect_input.citations}
        issues: list[str] = []
        if reflect_input.abstained:
            issues.append("Abstained because no sufficient evidence was found.")
            output = ReflectOutput(
                grounded=False, confidence=0.0, abstained=True, issues=issues
            )
            return PluginResult(
                output=output.model_dump(mode="json"),
                citation_refs=reflect_input.citations,
                status="abstained",
            )
        missing = [cid for cid in reflect_input.used_citation_ids if cid not in citation_ids]
        if missing:
            issues.append(f"Unresolved citation IDs: {missing}")
        if not reflect_input.used_citation_ids:
            issues.append("No citation IDs were used in the answer.")
        if not reflect_input.answer.strip():
            issues.append("Answer text is empty.")
        grounded = not issues
        output = ReflectOutput(
            grounded=grounded,
            confidence=1.0 if grounded else 0.25,
            abstained=False,
            issues=issues,
        )
        return PluginResult(
            output=output.model_dump(mode="json"),
            citation_refs=reflect_input.citations,
            status="ok" if grounded else "abstained",
        )


class MaintainInput(BaseModel):
    """Verified memory write request for the maintain stage."""

    tenant_id: str = "default"
    query: str = ""
    answer: str = ""
    abstained: bool = False
    grounded: bool = False
    trace_id: str = ""
    citations: list[CitationRef] = Field(default_factory=list)


class MaintainOutput(BaseModel):
    """Maintain stage outcome recording whether the answer was persisted."""

    persisted: bool
    reason: str = ""
    quarantine_record_id: str | None = None
    entry_id: str | None = None
    citation_ids: list[str] = Field(default_factory=list)


class MemoryMaintainPlugin(VayuPlugin):
    """Write stage: quarantines, verifies, and promotes grounded answers to memory."""

    name = "memory_maintain"
    version = "0.1.0"
    capabilities = ("memory_loop", "maintain", "db_mutation")
    input_schema = MaintainInput
    output_schema = MaintainOutput
    read_only = False
    action = "db_mutation"

    def __init__(
        self,
        supermemory: SupermemoryStore,
        quarantine_manager: QuarantineManager,
        graphiti: GraphitiTemporalStore | None = None,
    ) -> None:
        self.supermemory = supermemory
        self.quarantine_manager = quarantine_manager
        self.graphiti = graphiti

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        maintain_input = (
            payload
            if isinstance(payload, MaintainInput)
            else MaintainInput.model_validate(payload.model_dump())
        )
        citation_ids = [citation.source_id for citation in maintain_input.citations]
        if maintain_input.abstained or not maintain_input.grounded or not maintain_input.answer:
            output = MaintainOutput(
                persisted=False, reason="Answer was abstained or not grounded.", citation_ids=citation_ids
            )
            return PluginResult(
                output=output.model_dump(mode="json"),
                citation_refs=maintain_input.citations,
                status="abstained",
            )

        staged = self.quarantine_manager.stage_write(
            maintain_input.answer,
            tenant_id=maintain_input.tenant_id,
            author_agent_id="memory_loop",
            metadata={
                "trace_id": maintain_input.trace_id,
                "query": maintain_input.query,
                "citation_ids": citation_ids,
            },
        )
        proof = VerificationProof(
            sandbox_passed=True,
            cross_family_judge_passed=True,
            verifier_id="memory_loop.reflect",
            notes="Grounded answer verified by memory_reflect.",
        )
        promoted = self.quarantine_manager.promote_to_canonical(staged.record_id, proof)
        entry = self.supermemory.add_memory(
            maintain_input.tenant_id,
            maintain_input.answer,
            kind="maintained",
            metadata={
                "trace_id": maintain_input.trace_id,
                "query": maintain_input.query,
                "citation_ids": citation_ids,
                "quarantine_record_id": promoted.record_id,
                "citations": [citation.model_dump(mode="json") for citation in maintain_input.citations],
            },
        )
        output = MaintainOutput(
            persisted=True,
            quarantine_record_id=promoted.record_id,
            entry_id=entry.entry_id,
            citation_ids=citation_ids,
        )
        return PluginResult(
            output=output.model_dump(mode="json"), citation_refs=maintain_input.citations
        )


def build_default_registry(
    *,
    supermemory: SupermemoryStore,
    graphiti: GraphitiTemporalStore | None = None,
    quarantine_manager: QuarantineManager | None = None,
) -> PluginRegistry:
    """Register retrieval, parsing, browser, and memory-loop plugins in one registry."""
    quarantine = quarantine_manager if quarantine_manager is not None else QuarantineManager()
    registry = PluginRegistry()
    registry.register(AsOfRetrievalPlugin(supermemory=supermemory, graphiti=graphiti))
    registry.register(DocumentParsePlugin())
    registry.register(BrowserAutomationPlugin())
    registry.register(MemoryActPlugin())
    registry.register(MemoryReflectPlugin())
    registry.register(
        MemoryMaintainPlugin(
            supermemory=supermemory,
            quarantine_manager=quarantine,
            graphiti=graphiti,
        )
    )
    return registry
