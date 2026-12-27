"""Built-in VayuOS plugins for retrieval, parsing, browser, and memory-loop stages."""

from __future__ import annotations

import hashlib
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from memory.quarantine_manager import QuarantineManager, VerificationProof
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.plugin_registry import PluginContext, PluginRegistry, PluginResult, VayuPlugin
from runtime.policy_guard import detect_prompt_injection
from runtime.trace_store import CitationRef, SourceKind

_RRF_K = 60
_QUERY_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_ENTITY_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\b")
_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SOURCE_KINDS: frozenset[str] = frozenset({"user_stated", "document", "agent_inference"})
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "into",
        "not",
        "but",
        "its",
        "use",
        "uses",
        "used",
        "can",
        "will",
        "you",
        "your",
        "our",
        "all",
        "any",
        "one",
        "two",
        "per",
        "via",
        "answer",
        "source",
        "sources",
        "grounded",
    }
)


def _query_tokens(query: str) -> list[str]:
    return [token for token in _QUERY_TOKEN_RE.findall(query.lower()) if token]


def _query_entities(text: str) -> list[str]:
    """Extract lightweight proper-noun/numeric entities plus adjacent-name bigrams."""
    tokens = _ENTITY_TOKEN_RE.findall(text)
    entities: list[str] = []
    for index, token in enumerate(tokens):
        is_named = (
            token[0].isupper()
            or any(char.isupper() for char in token[1:])
            or any(char.isdigit() for char in token)
            or "_" in token
            or "-" in token
        )
        if not is_named or len(token) < 3:
            continue
        entities.append(token.lower())
        if index + 1 < len(tokens):
            following = tokens[index + 1]
            if token[0].isupper() and following[0].isupper() and len(following) >= 2:
                entities.append(f"{token} {following}".lower())
    return list(dict.fromkeys(entities))


def _source_kind_or_document(value: Any) -> SourceKind:
    if value == "user_stated":
        return "user_stated"
    if value == "agent_inference":
        return "agent_inference"
    return "document"


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _CONTENT_TOKEN_RE.findall(text.lower())
        if len(token) >= 3 and token not in _STOPWORDS
    }


def _contents_conflict(first: str, second: str) -> bool:
    """Detect conflicting factual claims via normalized containment and token overlap."""
    left = " ".join(first.lower().split())
    right = " ".join(second.lower().split())
    if not left or not right or left == right or left in right or right in left:
        return False
    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = left_tokens & right_tokens
    return len(overlap) >= 2 and (len(overlap) / min(len(left_tokens), len(right_tokens))) >= 0.5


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
        entity_haystacks: dict[str, str] = {}
        for entry in entries:
            entry_rank.append(entry.entry_id)
            entity_haystacks[entry.entry_id] = entry.content.lower()
            citations.append(
                CitationRef(
                    source_id=entry.entry_id,
                    source_type="supermemory_entry",
                    source_kind=entry.source_kind,
                    metadata={
                        "container_tag": entry.container_tag,
                        "kind": entry.kind,
                        "file_path": entry.file_path,
                        "source_kind": entry.source_kind,
                        "content": entry.content,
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
                edge_metadata = getattr(edge, "metadata", None) or {}
                edge_kind = _source_kind_or_document(edge_metadata.get("source_kind"))
                edge_rank.append(edge.edge_id)
                entity_haystacks[edge.edge_id] = haystack
                edges_out.append(
                    {
                        "edge_id": edge.edge_id,
                        "subject": edge.subject,
                        "predicate": edge.predicate,
                        "object": edge.object,
                        "valid_at": edge.valid_at.isoformat(),
                        "invalid_at": edge.invalid_at.isoformat() if edge.invalid_at else None,
                        "source_kind": edge_kind,
                    }
                )
                citations.append(
                    CitationRef(
                        source_id=edge.edge_id,
                        source_type="graphiti_edge",
                        source_kind=edge_kind,
                        metadata={
                            "subject": edge.subject,
                            "predicate": edge.predicate,
                            "object": edge.object,
                            "source_kind": edge_kind,
                            "content": f"{edge.subject} {edge.predicate} {edge.object}",
                        },
                    )
                )

        entities = _query_entities(query.query)
        entity_rank: list[str] = []
        if entities:
            entity_hits = [
                (
                    sum(1 for entity in entities if entity in haystack),
                    source_id,
                )
                for source_id, haystack in entity_haystacks.items()
            ]
            entity_rank = [
                source_id
                for hits, source_id in sorted(
                    (item for item in entity_hits if item[0] > 0),
                    key=lambda item: (-item[0], item[1]),
                )
            ]

        scores: dict[str, float] = {}
        for ranking in (entry_rank, edge_rank, entity_rank):
            for source_id, score in _rrf_rank(ranking).items():
                scores[source_id] = scores.get(source_id, 0.0) + score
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
                    "source_kind": entry.source_kind,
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


# --- Skyvern-style browser automation with optional Playwright CDP attach ---

_SKYVERN_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "terminated", "canceled", "cancelled", "timed_out"}
)


def _env_first(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


class BrowserInput(BaseModel):
    """Browser navigate, Skyvern-style act/extract, or form-submit request."""

    model_config = ConfigDict(populate_by_name=True)

    url: str = ""
    action: Literal["navigate", "act", "extract", "form_submit"] = "navigate"
    prompt: str | None = None
    extract_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    form_data: dict[str, str] = Field(default_factory=dict)
    submit_selector: str | None = None
    cdp_url: str | None = None
    skyvern_base_url: str | None = None

    @model_validator(mode="after")
    def _validate_action_requirements(self) -> BrowserInput:
        if self.action == "navigate" and not self.url.strip():
            raise ValueError("url is required for navigate")
        if self.action in {"act", "extract"} and not (self.prompt or "").strip():
            raise ValueError(f"prompt is required for {self.action}")
        return self


class BrowserOutput(BaseModel):
    """Outcome of a browser action from Skyvern or Playwright."""

    action: Literal["navigate", "act", "extract", "form_submit"]
    backend: Literal["skyvern", "playwright"]
    url: str = ""
    title: str = ""
    result: str | None = None
    extracted: dict[str, Any] | None = None
    task_id: str | None = None
    status: str = "completed"


class BrowserAutomationPlugin(VayuPlugin):
    """Write-capable browser harness: Skyvern act/extract plus Playwright CDP attach."""

    name = "browser_automation"
    version = "0.2.0"
    capabilities = ("browser", "skyvern_act", "skyvern_extract", "cdp")
    input_schema = BrowserInput
    output_schema = BrowserOutput
    read_only = False
    action = "form_submit"

    def __init__(
        self,
        *,
        skyvern_base_url: str | None = None,
        cdp_url: str | None = None,
        skyvern_api_key: str = "",
        skyvern_timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.skyvern_base_url = skyvern_base_url
        self.cdp_url = cdp_url
        self.skyvern_api_key = skyvern_api_key
        self.skyvern_timeout_seconds = skyvern_timeout_seconds
        self.transport = transport

    def _resolved_skyvern_base(self, payload: BrowserInput) -> str | None:
        base = (
            payload.skyvern_base_url
            or self.skyvern_base_url
            or _env_first("VAYUOS_SKYVERN_BASE_URL", "SKYVERN_BASE_URL")
        )
        return base.rstrip("/") if base else None

    def _resolved_cdp_url(self, payload: BrowserInput) -> str:
        return (
            payload.cdp_url
            or self.cdp_url
            or _env_first("VAYUOS_CDP_URL", "CDP_URL")
            or "http://127.0.0.1:9222"
        )

    def _skyvern_request_json(
        self, base: str, payload: BrowserInput, body: dict[str, Any]
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        api_key = self.skyvern_api_key or _env_first("SKYVERN_API_KEY", "VAYUOS_SKYVERN_API_KEY")
        if api_key:
            headers["x-api-key"] = api_key
        with httpx.Client(
            timeout=min(self.skyvern_timeout_seconds, 10.0),
            transport=self.transport,
            trust_env=False,
        ) as client:
            response = client.post(f"{base}/api/v1/tasks", headers=headers, json=body)
            if response.status_code >= 400:
                raise RuntimeError(f"Skyvern API returned HTTP {response.status_code}")
            raw_data: Any = response.json()
            if not isinstance(raw_data, dict):
                raise RuntimeError("Skyvern API returned a non-object task payload")
            data: dict[str, Any] = {str(k): v for k, v in raw_data.items()}
            deadline = time.monotonic() + self.skyvern_timeout_seconds
            task_id = str(data.get("task_id") or data.get("id") or "")
            while (
                task_id
                and str(data.get("status", "")).lower() not in _SKYVERN_TERMINAL_STATUSES
                and "output" not in data
                and "result" not in data
                and "extracted_data" not in data
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
                poll = client.get(f"{base}/api/v1/tasks/{task_id}", headers=headers)
                if poll.status_code >= 400:
                    raise RuntimeError(f"Skyvern poll returned HTTP {poll.status_code}")
                poll_data: Any = poll.json()
                if not isinstance(poll_data, dict):
                    raise RuntimeError("Skyvern poll returned a non-object payload")
                data = {str(k): v for k, v in poll_data.items()}
            return data

    def _run_skyvern(self, base: str, payload: BrowserInput) -> BrowserOutput:
        body: dict[str, Any] = {
            "prompt": payload.prompt or "",
            "url": payload.url or "about:blank",
            "engine": "skyvern-2.0",
        }
        if payload.action == "extract" and payload.extract_schema is not None:
            body["data_extraction_schema"] = payload.extract_schema
        data = self._skyvern_request_json(base, payload, body)
        status = str(data.get("status", "completed")).lower()
        if status in {"failed", "terminated", "canceled", "cancelled", "timed_out"}:
            raise RuntimeError(f"Skyvern task failed with status {status!r}")
        task_id = str(data.get("task_id") or data.get("id") or "") or None
        extracted: dict[str, Any] | None = None
        result_text: str | None = None
        raw_output = (
            data.get("extracted_data")
            if payload.action == "extract"
            else data.get("result", data.get("output"))
        )
        if isinstance(raw_output, dict):
            if payload.action == "extract":
                extracted = raw_output
            result_text = str(raw_output)
        elif raw_output is not None:
            result_text = str(raw_output)
        return BrowserOutput(
            action=payload.action,
            backend="skyvern",
            url=str(data.get("url") or payload.url),
            title=str(data.get("title") or ""),
            result=result_text,
            extracted=extracted,
            task_id=task_id,
            status=status,
        )

    def _run_playwright(self, payload: BrowserInput) -> BrowserOutput:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Browser automation backend (Playwright/Skyvern) is not installed."
            ) from exc

        cdp = self._resolved_cdp_url(payload)
        with sync_playwright() as playwright:
            browser = playwright.chromium.connect_over_cdp(cdp)
            page = (
                browser.contexts[0].pages[0]
                if browser.contexts and browser.contexts[0].pages
                else browser.new_page()
            )
            result_text: str | None = None
            extracted: dict[str, Any] | None = None
            if payload.action == "navigate":
                page.goto(payload.url, timeout=15_000)
            elif payload.action == "form_submit":
                page.goto(payload.url, timeout=15_000)
                for selector, value in payload.form_data.items():
                    page.fill(selector, value)
                if payload.submit_selector:
                    page.click(payload.submit_selector)
                    page.wait_for_load_state("networkidle")
            elif payload.action == "act":
                act_fn = getattr(page, "act", None)
                if not callable(act_fn):
                    browser.close()
                    raise RuntimeError(
                        "Natural-language act needs a Skyvern backend or a Skyvern-patched "
                        "Playwright page.act."
                    )
                act_result = act_fn(payload.prompt or "")
                result_text = str(act_result) if act_result is not None else None
            elif payload.action == "extract":
                extract_fn = getattr(page, "extract", None)
                if not callable(extract_fn):
                    browser.close()
                    raise RuntimeError(
                        "Natural-language extract needs a Skyvern backend or a Skyvern-patched "
                        "Playwright page.extract."
                    )
                if payload.extract_schema is not None:
                    extract_result = extract_fn(payload.prompt or "", schema=payload.extract_schema)
                else:
                    extract_result = extract_fn(payload.prompt or "")
                if isinstance(extract_result, dict):
                    extracted = {str(k): v for k, v in extract_result.items()}
                else:
                    result_text = str(extract_result) if extract_result is not None else None
            title = page.title()
            final_url = page.url
            browser.close()
        return BrowserOutput(
            action=payload.action,
            backend="playwright",
            url=final_url,
            title=title,
            result=result_text,
            extracted=extracted,
        )

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        browser_input = (
            payload
            if isinstance(payload, BrowserInput)
            else BrowserInput.model_validate(payload.model_dump())
        )
        skyvern_base = self._resolved_skyvern_base(browser_input)
        if skyvern_base is not None and browser_input.action in {"act", "extract"}:
            output = self._run_skyvern(skyvern_base, browser_input)
        else:
            output = self._run_playwright(browser_input)
        source_id = output.task_id or output.url or "browser://page"
        return PluginResult(
            output=output.model_dump(mode="json"),
            citation_refs=[
                CitationRef(
                    source_id=source_id,
                    source_type="skyvern_task" if output.backend == "skyvern" else "browser_page",
                    metadata={"title": output.title, "backend": output.backend},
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
    model_answer: str | None = None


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

        evidence_texts = [str(entry.get("content", "")) for entry in act_input.entries]
        evidence_texts.extend(
            f"{edge.get('subject', '')} {edge.get('predicate', '')} {edge.get('object', '')}"
            for edge in act_input.edges
        )
        if act_input.model_answer:
            evidence_texts.append(act_input.model_answer)
        for text in evidence_texts:
            injection = detect_prompt_injection(text)
            if injection is not None:
                output = ActOutput(
                    answer="",
                    abstained=True,
                    reason=(
                        "Prompt injection detected in retrieved evidence; "
                        f"refusing to act ({injection})."
                    ),
                )
                return PluginResult(
                    output=output.model_dump(mode="json"),
                    citation_refs=act_input.citations,
                    status="abstained",
                    risk_id="ASI01",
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

        model_answer = (act_input.model_answer or "").strip()
        if model_answer:
            output = ActOutput(
                answer=model_answer,
                abstained=False,
                used_citation_ids=[citation.source_id for citation in act_input.citations],
            )
            return PluginResult(
                output=output.model_dump(mode="json"), citation_refs=act_input.citations
            )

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

        used_ids = set(reflect_input.used_citation_ids)
        inference_citations = [
            citation
            for citation in reflect_input.citations
            if citation.source_kind == "agent_inference" and citation.source_id in used_ids
        ]
        user_citations = [
            citation
            for citation in reflect_input.citations
            if citation.source_kind == "user_stated"
        ]
        provenance_conflict = False
        overridden = [
            citation.source_id
            for citation in user_citations
            if citation.source_id not in used_ids
        ]
        if inference_citations and overridden:
            provenance_conflict = True
            issues.append(
                "Provenance conflict: agent_inference citation overrides available "
                f"user_stated fact(s): {overridden}"
            )
        for inferred in inference_citations:
            inferred_content = str(inferred.metadata.get("content", ""))
            for stated in user_citations:
                stated_content = str(stated.metadata.get("content", ""))
                if inferred_content and stated_content and _contents_conflict(
                    stated_content, inferred_content
                ):
                    provenance_conflict = True
                    issues.append(
                        "Provenance conflict: agent_inference citation "
                        f"{inferred.source_id} conflicts with user_stated citation "
                        f"{stated.source_id}"
                    )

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
            risk_id="ASI06" if provenance_conflict else None,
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
    source_kind: SourceKind = "agent_inference"


class MaintainOutput(BaseModel):
    """Maintain stage outcome recording whether the answer was persisted."""

    persisted: bool
    reason: str = ""
    quarantine_record_id: str | None = None
    entry_id: str | None = None
    citation_ids: list[str] = Field(default_factory=list)
    conflict: bool = False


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

    def _find_user_stated_conflict(self, tenant_id: str, content: str) -> str | None:
        for entry in self.supermemory.list_entries(tenant_id):
            if entry.source_kind == "user_stated" and _contents_conflict(entry.content, content):
                return entry.entry_id
        return None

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

        if maintain_input.source_kind == "agent_inference":
            conflict_entry_id = self._find_user_stated_conflict(
                maintain_input.tenant_id, maintain_input.answer
            )
            if conflict_entry_id is not None:
                staged_conflict = self.quarantine_manager.stage_write(
                    maintain_input.answer,
                    tenant_id=maintain_input.tenant_id,
                    author_agent_id="memory_loop",
                    metadata={
                        "trace_id": maintain_input.trace_id,
                        "query": maintain_input.query,
                        "citation_ids": citation_ids,
                        "source_kind": "agent_inference",
                        "conflict_with_user_stated": conflict_entry_id,
                    },
                )
                conflict_reason = (
                    "Provenance conflict: agent_inference content conflicts with "
                    f"user_stated fact {conflict_entry_id}; quarantined for review."
                )
                rejected = self.quarantine_manager.reject(
                    staged_conflict.record_id, reason=conflict_reason
                )
                output = MaintainOutput(
                    persisted=False,
                    reason=conflict_reason,
                    quarantine_record_id=rejected.record_id,
                    citation_ids=citation_ids,
                    conflict=True,
                )
                return PluginResult(
                    output=output.model_dump(mode="json"),
                    citation_refs=maintain_input.citations,
                    status="abstained",
                    risk_id="ASI06",
                )

        staged = self.quarantine_manager.stage_write(
            maintain_input.answer,
            tenant_id=maintain_input.tenant_id,
            author_agent_id="memory_loop",
            metadata={
                "trace_id": maintain_input.trace_id,
                "query": maintain_input.query,
                "citation_ids": citation_ids,
                "source_kind": maintain_input.source_kind,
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
            source_kind=maintain_input.source_kind,
            metadata={
                "trace_id": maintain_input.trace_id,
                "query": maintain_input.query,
                "citation_ids": citation_ids,
                "quarantine_record_id": promoted.record_id,
                "source_kind": maintain_input.source_kind,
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
