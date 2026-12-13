"""Karpathy-style Markdown wiki compiler enforcing concise ASD-STE100 technical prose."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _slugify(text: str) -> str:
    """Convert a title or filename stem into a URL/file-safe lowercase slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "untitled"


_PHRASE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin order to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bdue to the fact that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bat this point in time\b", re.IGNORECASE), "now"),
    (re.compile(r"\bit is important to note that\b,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\bwith respect to\b", re.IGNORECASE), "about"),
    (re.compile(r"\butilizes\b", re.IGNORECASE), "uses"),
    (re.compile(r"\butilize\b", re.IGNORECASE), "use"),
    (re.compile(r"\butilized\b", re.IGNORECASE), "used"),
    (re.compile(r"\bdemonstrates\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bdemonstrate\b", re.IGNORECASE), "show"),
    (re.compile(r"\bfacilitates\b", re.IGNORECASE), "helps"),
    (re.compile(r"\bfacilitate\b", re.IGNORECASE), "help"),
)

_STOP_WORD_GUARD = (
    r"(?!before\b|after\b|when\b|while\b|if\b|to\b|in\b|on\b|for\b|with\b|"
    r"that\b|which\b|and\b|or\b|because\b)"
)

_PASSIVE_BY_RE = re.compile(
    rf"\b([A-Za-z][A-Za-z0-9_-]*(?:\s+{_STOP_WORD_GUARD}[A-Za-z0-9_-]+){{0,2}})\s+"
    r"(is|are|was|were)\s+([a-z]+ed)\s+by\s+"
    rf"([A-Za-z][A-Za-z0-9_-]*(?:\s+{_STOP_WORD_GUARD}[A-Za-z0-9_-]+){{0,2}})\b"
)

_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:;\s+|,\s+(?:and|but|which|because|while)\s+)")


def _rewrite_passive_match(match: re.Match[str]) -> str:
    """Rewrite simple '<patient> is/was <verb>ed by <agent>' into active voice."""
    patient = match.group(1).strip()
    aux = match.group(2).lower()
    participle = match.group(3).lower()
    agent = match.group(4).strip()

    if aux in {"is", "are"}:
        if participle.endswith("ied") and len(participle) > 4:
            verb = participle[:-3] + "ies" if aux == "is" else participle[:-3] + "y"
        elif participle.endswith(("ched", "shed", "ssed", "xed", "zed")):
            verb = participle[:-2] + ("es" if aux == "is" else "")
        elif participle.endswith("ed"):
            stem = participle[:-1] if participle.endswith(("ated", "ized", "used", "ored", "ated")) else participle[:-2]
            verb = stem + ("s" if aux == "is" else "")
        else:
            verb = participle
    else:
        verb = participle

    agent_cap = agent[0].upper() + agent[1:] if match.group(1)[0].isupper() else agent
    patient_low = patient[0].lower() + patient[1:] if len(patient) > 1 and patient[0].isupper() else patient
    return f"{agent_cap} {verb} {patient_low}"


def enforce_ste100_sentence(sentence: str, *, max_words: int = 20) -> list[str]:
    """Normalize a single sentence into concise active-voice <= max_words chunks."""
    cleaned = " ".join(sentence.strip().split())
    if not cleaned:
        return []

    for pattern, repl in _PHRASE_REPLACEMENTS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _PASSIVE_BY_RE.sub(_rewrite_passive_match, cleaned)
    cleaned = " ".join(cleaned.split()).rstrip(".!?")
    if not cleaned:
        return []

    def _finalize(fragment: str) -> list[str]:
        words = fragment.strip().rstrip(",;:").split()
        if not words:
            return []
        out: list[str] = []
        for idx in range(0, len(words), max_words):
            chunk_words = words[idx : idx + max_words]
            chunk = " ".join(chunk_words)
            chunk = chunk[0].upper() + chunk[1:] if len(chunk) > 1 else chunk.upper()
            out.append(chunk + ".")
        return out

    if len(cleaned.split()) <= max_words:
        return _finalize(cleaned)

    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(cleaned) if part.strip()]
    results: list[str] = []
    for clause in clauses:
        results.extend(_finalize(clause))
    return results


def enforce_ste100_text(text: str, *, max_words: int = 20) -> str:
    """Convert Markdown prose into concise active-voice ASD-STE100 compliant text."""
    output_lines: list[str] = []
    in_code_fence = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            output_lines.append(raw_line)
            continue
        if in_code_fence or not stripped or stripped.startswith("#"):
            output_lines.append(raw_line)
            continue

        bullet_prefix = ""
        body = stripped
        if stripped.startswith(("- ", "* ")):
            bullet_prefix = stripped[:2]
            body = stripped[2:].strip()

        raw_sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        normalized_sentences: list[str] = []
        for sent in raw_sentences:
            normalized_sentences.extend(enforce_ste100_sentence(sent, max_words=max_words))

        if normalized_sentences:
            output_lines.append(bullet_prefix + " ".join(normalized_sentences))

    return "\n".join(output_lines).strip()


def measure_ste100_compliance(text: str, *, max_words: int = 20) -> float:
    """Return the fraction of prose sentences meeting <= max_words and active-voice checks."""
    sentences: list[str] = []
    in_code_fence = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("- ", "* ")):
            stripped = stripped[2:].strip()
        for sent in re.split(r"(?<=[.!?])\s+", stripped):
            if sent.strip():
                sentences.append(sent.strip())

    if not sentences:
        return 1.0

    compliant = 0
    for sent in sentences:
        words = sent.rstrip(".!?").split()
        has_passive = _PASSIVE_BY_RE.search(sent) is not None
        if len(words) <= max_words and not has_passive:
            compliant += 1
    return compliant / len(sentences)


class _RawNoteRecord(BaseModel):
    """Internal raw Markdown note queued for wiki compilation."""

    note_id: str
    tenant_id: str
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)
    source_path: str
    hit_count: int = 1


class WikiDocument(BaseModel):
    """Compiled concept document emitted under wiki/concepts/<slug>.md."""

    slug: str
    title: str
    tenant_id: str = "default"
    content: str
    summary: str
    tags: list[str] = Field(default_factory=list)
    source_paths: list[str] = Field(default_factory=list)
    hit_count: int = 1
    ste100_compliance_ratio: float = 1.0
    updated_at: datetime = Field(default_factory=_utc_now)


class KarpathyWikiCompiler:
    """Compiles raw/ Markdown notes into wiki/index.md, wiki/hot.md, and wiki/concepts/."""

    def __init__(
        self,
        root_dir: Path | str | None = None,
        *,
        raw_dir: Path | str | None = None,
        wiki_dir: Path | str | None = None,
        max_words_per_sentence: int = 20,
    ) -> None:
        base = Path(root_dir) if root_dir is not None else None
        self.raw_dir: Path | None = (
            Path(raw_dir) if raw_dir is not None else (base / "raw" if base is not None else None)
        )
        self.wiki_dir: Path | None = (
            Path(wiki_dir) if wiki_dir is not None else (base / "wiki" if base is not None else None)
        )
        self.max_words_per_sentence = max_words_per_sentence
        self._raw_notes: dict[str, _RawNoteRecord] = {}
        self._documents: dict[tuple[str, str], WikiDocument] = {}

    def add_raw_note(
        self,
        title: str,
        content: str,
        *,
        tenant_id: str = "default",
        tags: Sequence[str] | None = None,
        source_name: str | None = None,
        hit_count: int = 1,
        persist_raw: bool = True,
    ) -> Path | None:
        """Register a raw Markdown/paper note and optionally write it into raw/."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        slug = _slugify(title)
        fname = source_name or f"{slug}.md"
        note_key = f"{tenant_id}:{fname}"
        written_path: Path | None = None

        if persist_raw and self.raw_dir is not None:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            written_path = self.raw_dir / fname
            written_path.write_text(f"# {title}\n\n{content.strip()}\n", encoding="utf-8")

        self._raw_notes[note_key] = _RawNoteRecord(
            note_id=note_key,
            tenant_id=tenant_id,
            title=title.strip(),
            content=content,
            tags=list(tags) if tags else [],
            source_path=str(written_path or fname),
            hit_count=hit_count,
        )
        return written_path

    def _ingest_raw_directory(self, default_tenant_id: str) -> None:
        """Scan raw_dir for Markdown files not yet registered in memory."""
        if self.raw_dir is None or not self.raw_dir.exists():
            return

        known_paths = {note.source_path for note in self._raw_notes.values()}
        for md_path in sorted(self.raw_dir.rglob("*.md")):
            resolved = str(md_path)
            if resolved in known_paths:
                continue
            text = md_path.read_text(encoding="utf-8")
            title = md_path.stem.replace("-", " ").replace("_", " ").title()
            for line in text.splitlines():
                if line.strip().startswith("# "):
                    title = line.strip()[2:].strip()
                    break
            rel = md_path.relative_to(self.raw_dir).as_posix()
            note_key = f"{default_tenant_id}:{rel}"
            if note_key not in self._raw_notes:
                self._raw_notes[note_key] = _RawNoteRecord(
                    note_id=note_key,
                    tenant_id=default_tenant_id,
                    title=title,
                    content=text,
                    tags=[],
                    source_path=resolved,
                    hit_count=1,
                )

    @staticmethod
    def _extract_summary(compiled_body: str, title: str) -> str:
        """Extract a concise one-sentence summary from compiled STE-100 prose."""
        for line in compiled_body.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("```"):
                continue
            if stripped.startswith(("- ", "* ")):
                stripped = stripped[2:].strip()
            first_sent = re.split(r"(?<=[.!?])\s+", stripped)[0].strip()
            if first_sent:
                return first_sent
        return f"{title} summary."

    def compile(self, *, tenant_id: str | None = None) -> list[WikiDocument]:
        """Compile raw notes into STE-100 concept docs, index.md, and hot.md."""
        target_tenant = tenant_id or "default"
        self._ingest_raw_directory(target_tenant)

        compiled: list[WikiDocument] = []
        for note in self._raw_notes.values():
            if tenant_id is not None and note.tenant_id != tenant_id:
                continue

            slug = _slugify(note.title)
            body_lines = [
                line
                for line in note.content.splitlines()
                if not (line.strip().startswith("# ") and line.strip()[2:].strip() == note.title)
            ]
            body_raw = "\n".join(body_lines).strip()
            ste_body = enforce_ste100_text(
                body_raw or f"{note.title} defines a core system concept.",
                max_words=self.max_words_per_sentence,
            )
            ratio = measure_ste100_compliance(
                ste_body,
                max_words=self.max_words_per_sentence,
            )
            summary = self._extract_summary(ste_body, note.title)
            doc = WikiDocument(
                slug=slug,
                title=note.title,
                tenant_id=note.tenant_id,
                content=ste_body,
                summary=summary,
                tags=list(note.tags),
                source_paths=[note.source_path],
                hit_count=note.hit_count,
                ste100_compliance_ratio=ratio,
                updated_at=_utc_now(),
            )
            self._documents[(note.tenant_id, slug)] = doc
            compiled.append(doc)

        if self.wiki_dir is not None:
            self._write_wiki_tree()

        return compiled

    def _write_wiki_tree(self) -> None:
        """Persist concepts/<slug>.md, index.md, and hot.md under wiki_dir."""
        if self.wiki_dir is None:
            return
        concepts_dir = self.wiki_dir / "concepts"
        concepts_dir.mkdir(parents=True, exist_ok=True)

        all_docs = sorted(
            self._documents.values(),
            key=lambda d: (d.slug, d.tenant_id),
        )
        for doc in all_docs:
            tags_line = ", ".join(doc.tags) if doc.tags else "general"
            concept_md = (
                f"# {doc.title}\n\n"
                f"- Tenant: {doc.tenant_id}\n"
                f"- Tags: {tags_line}\n"
                f"- STE-100 Score: {doc.ste100_compliance_ratio:.2f}\n\n"
                f"{doc.content}\n"
            )
            (concepts_dir / f"{doc.slug}.md").write_text(concept_md, encoding="utf-8")

        index_lines = ["# Knowledge Wiki Index", ""]
        for doc in all_docs:
            index_lines.append(f"- [{doc.title}](concepts/{doc.slug}.md) - {doc.summary}")
        (self.wiki_dir / "index.md").write_text(
            "\n".join(index_lines).rstrip() + "\n",
            encoding="utf-8",
        )

        hot_docs = sorted(
            all_docs,
            key=lambda d: (d.hit_count, d.updated_at),
            reverse=True,
        )
        hot_lines = ["# Hot Concepts", ""]
        for doc in hot_docs[:10]:
            hot_lines.append(
                f"- [{doc.title}](concepts/{doc.slug}.md) (hits: {doc.hit_count}) - {doc.summary}"
            )
        (self.wiki_dir / "hot.md").write_text(
            "\n".join(hot_lines).rstrip() + "\n",
            encoding="utf-8",
        )

    def list_documents(self, *, tenant_id: str | None = None) -> list[WikiDocument]:
        """Return compiled WikiDocuments, optionally filtered by tenant_id."""
        return [
            doc
            for doc in self._documents.values()
            if tenant_id is None or doc.tenant_id == tenant_id
        ]

    def purge_tenant(self, tenant_id: str) -> int:
        """Remove all raw notes and compiled wiki pages owned by tenant_id."""
        raw_keys = [k for k, note in self._raw_notes.items() if note.tenant_id == tenant_id]
        for key in raw_keys:
            note = self._raw_notes.pop(key)
            if self.raw_dir is not None:
                candidate = Path(note.source_path)
                if candidate.is_file():
                    candidate.unlink()

        doc_keys = [k for k in self._documents if k[0] == tenant_id]
        removed_slugs: set[str] = set()
        for doc_key in doc_keys:
            doc = self._documents.pop(doc_key)
            removed_slugs.add(doc.slug)

        if self.wiki_dir is not None:
            concepts_dir = self.wiki_dir / "concepts"
            remaining_slugs = {doc.slug for doc in self._documents.values()}
            for slug in removed_slugs - remaining_slugs:
                concept_file = concepts_dir / f"{slug}.md"
                if concept_file.exists():
                    concept_file.unlink()
            self._write_wiki_tree()

        return len(doc_keys)
