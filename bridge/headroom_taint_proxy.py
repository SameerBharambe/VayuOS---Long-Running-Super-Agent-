"""Headroom-style reversible log/code compression and KV-cache prefix alignment with IFC taint."""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from ontology.taint_tracker import ProvenanceEnvelope, TaintLevel, max_taint

_ERROR_RE = re.compile(
    r"(?i)\b(error|exception|traceback|fatal|panic|critical|failed|failure|"
    r"assertionerror|segfault|oom|exit\s+code\s+[1-9]\d*)\b"
    r'|^\s*File\s+".*",\s+line\s+\d+|^\s+at\s+\S+'
)
_WARN_RE = re.compile(r"(?i)\b(warn|warning|deprecated|retry|timeout|throttl\w*)\b")
_STRUCT_RE = re.compile(
    r"^\s*(?:={3,}|-{3,}|#{1,6}\s+|[\{\}\[\]]\s*$|\[[A-Za-z0-9_.:-]+\]\s*$)"
)

_TS_ISO_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_TS_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_NUM_RE = re.compile(r"\b\d+\b")


def _normalize_log_template(line: str) -> str:
    """Normalize volatile tokens (timestamps, UUIDs, IPs, numbers) into a template key."""
    tmpl = _TS_ISO_RE.sub("<TS>", line.strip())
    tmpl = _TS_TIME_RE.sub("<TIME>", tmpl)
    tmpl = _UUID_RE.sub("<UUID>", tmpl)
    tmpl = _HEX_RE.sub("<HEX>", tmpl)
    tmpl = _IP_RE.sub("<IP>", tmpl)
    tmpl = _NUM_RE.sub("<NUM>", tmpl)
    return tmpl


def _canonicalize_prefix(prefix: str) -> str:
    """Canonicalize an immutable system prompt prefix for stable KV-cache hashing."""
    normalized = prefix.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip(" \t") for line in normalized.split("\n")]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    body = "\n".join(collapsed).strip()
    return f"{body}\n" if body else ""


@dataclass(slots=True)
class CompressionStats:
    """Quantitative metrics describing a compression pass."""

    original_lines: int
    compressed_lines: int
    original_chars: int
    compressed_chars: int
    deduplicated_lines: int
    preserved_priority_lines: int
    line_compression_ratio: float
    char_compression_ratio: float
    space_savings_ratio: float


@dataclass(slots=True)
class CompressedArtifact:
    """Reversible CCR artifact pairing compressed text with IFC provenance."""

    artifact_id: str
    mode: str
    compressed_text: str
    envelope: ProvenanceEnvelope
    source_taint: TaintLevel
    derived_taint: TaintLevel
    stats: CompressionStats
    kept_line_indices: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class KVAlignedPrompt:
    """Segregated prompt separating immutable KV-cacheable prefix from tainted tail."""

    canonical_prefix: str
    prefix_hash: str
    dynamic_tail: str
    prefix_taint: TaintLevel
    tail_taint: TaintLevel
    segregated: bool
    prefix_envelope: ProvenanceEnvelope
    tail_envelope: ProvenanceEnvelope
    combined_envelope: ProvenanceEnvelope

    def render_messages(self) -> list[dict[str, str]]:
        """Render segregated chat messages preserving KV-prefix immutability."""
        return [
            {"role": "system", "content": self.canonical_prefix},
            {"role": "user", "content": self.dynamic_tail},
        ]


@dataclass(slots=True)
class _CCRRecord:
    """Internal lossless backing record for Reversible Compression (CCR)."""

    raw_text: str
    envelope: ProvenanceEnvelope


class HeadroomTaintProxy:
    """Taint-aware context compressor (SmartCrusher, CodeCompressor, CacheAligner, CCR)."""

    def __init__(self) -> None:
        self._ccr_store: dict[str, _CCRRecord] = {}

    def _store_ccr(self, raw_text: str, taint: TaintLevel) -> tuple[str, ProvenanceEnvelope]:
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
        artifact_id = f"ccr-{digest}"
        existing = self._ccr_store.get(artifact_id)
        effective_taint = (
            max_taint(existing.envelope.context_taint, taint)
            if existing is not None
            else taint
        )
        raw_envelope = ProvenanceEnvelope(
            payload={"raw_text": raw_text, "artifact_id": artifact_id},
            field_taint={
                "raw_text": effective_taint,
                "artifact_id": effective_taint,
            },
            context_taint=effective_taint,
        )
        self._ccr_store[artifact_id] = _CCRRecord(
            raw_text=raw_text, envelope=raw_envelope
        )
        return artifact_id, raw_envelope

    def restore_ccr(self, artifact_id: str) -> str:
        """Losslessly restore original text for a previously compressed CCR artifact."""
        record = self._ccr_store.get(artifact_id)
        if record is None:
            raise KeyError(f"Unknown CCR artifact ID: {artifact_id!r}")
        return record.raw_text

    def restore_ccr_envelope(self, artifact_id: str) -> ProvenanceEnvelope:
        """Return the original raw ProvenanceEnvelope associated with a CCR artifact."""
        record = self._ccr_store.get(artifact_id)
        if record is None:
            raise KeyError(f"Unknown CCR artifact ID: {artifact_id!r}")
        return record.envelope

    def smart_crush(
        self,
        text: str,
        max_lines: int = 120,
        taint: TaintLevel = TaintLevel.UNTRUSTED_EXTERNAL,
    ) -> CompressedArtifact:
        """Compress logs/text via SmartCrusher while preserving errors and IFC taint."""
        if max_lines < 1:
            raise ValueError("max_lines must be >= 1")

        norm_taint = TaintLevel(taint)
        artifact_id, raw_envelope = self._store_ccr(text, norm_taint)
        lines = text.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            derived_env = raw_envelope.derive_output(
                {
                    "artifact_id": artifact_id,
                    "compressed_text": "",
                    "source_taint": norm_taint.value,
                }
            )
            return CompressedArtifact(
                artifact_id=artifact_id,
                mode="smart_crusher",
                compressed_text="",
                envelope=derived_env,
                source_taint=norm_taint,
                derived_taint=derived_env.context_taint,
                stats=CompressionStats(
                    original_lines=0,
                    compressed_lines=0,
                    original_chars=len(text),
                    compressed_chars=0,
                    deduplicated_lines=0,
                    preserved_priority_lines=0,
                    line_compression_ratio=1.0,
                    char_compression_ratio=1.0,
                    space_savings_ratio=0.0,
                ),
            )

        # Classify lines and compute template deduplication
        tier_by_idx: dict[int, int] = {}
        template_counts: dict[str, int] = {}
        first_idx_for_template: dict[str, int] = {}
        idx_to_template: dict[int, str] = {}
        dedup_count = 0

        for idx, line in enumerate(lines):
            if _ERROR_RE.search(line):
                tier_by_idx[idx] = 0
            elif _WARN_RE.search(line):
                tier_by_idx[idx] = 1
            elif _STRUCT_RE.search(line) or idx < 2 or idx >= total_lines - 2:
                tier_by_idx[idx] = 2
            else:
                tmpl = _normalize_log_template(line)
                idx_to_template[idx] = tmpl
                template_counts[tmpl] = template_counts.get(tmpl, 0) + 1
                if tmpl not in first_idx_for_template:
                    first_idx_for_template[tmpl] = idx
                    tier_by_idx[idx] = 3
                else:
                    dedup_count += 1
                    tier_by_idx[idx] = 4

        selected: set[int] = set()
        # Keep head/tail anchors first when budget permits
        anchor_indices = [i for i in (0, 1, total_lines - 2, total_lines - 1) if 0 <= i < total_lines]
        for idx in anchor_indices:
            if len(selected) < max_lines:
                selected.add(idx)

        # Fill by priority tier: 0 (errors) -> 1 (warnings) -> 2 (structural) -> 3 (unique templates)
        for tier in (0, 1, 2, 3):
            if len(selected) >= max_lines:
                break
            tier_indices = [i for i in range(total_lines) if tier_by_idx[i] == tier and i not in selected]
            remaining = max_lines - len(selected)
            if len(tier_indices) <= remaining:
                selected.update(tier_indices)
            else:
                # Deterministic uniform sampling preserving first & last items in this tier
                if remaining == 1:
                    selected.add(tier_indices[0])
                else:
                    step = (len(tier_indices) - 1) / (remaining - 1)
                    for pos in range(remaining):
                        selected.add(tier_indices[round(pos * step)])

        ordered_indices = sorted(selected)
        output_lines: list[str] = []
        priority_kept = 0
        for idx in ordered_indices:
            tier = tier_by_idx[idx]
            if tier in (0, 1, 2):
                priority_kept += 1
            line_text = lines[idx]
            matched_tmpl = idx_to_template.get(idx)
            if matched_tmpl is not None and template_counts.get(matched_tmpl, 1) > 1:
                line_text = f"{line_text}  [x{template_counts[matched_tmpl]}]"
            output_lines.append(line_text)

        compressed_text = "\n".join(output_lines)
        derived_env = raw_envelope.derive_output(
            {
                "artifact_id": artifact_id,
                "compressed_text": compressed_text,
                "source_taint": norm_taint.value,
            }
        )
        orig_chars = max(len(text), 1)
        comp_chars = len(compressed_text)
        stats = CompressionStats(
            original_lines=total_lines,
            compressed_lines=len(output_lines),
            original_chars=len(text),
            compressed_chars=comp_chars,
            deduplicated_lines=dedup_count,
            preserved_priority_lines=priority_kept,
            line_compression_ratio=round(len(output_lines) / total_lines, 6),
            char_compression_ratio=round(comp_chars / orig_chars, 6),
            space_savings_ratio=round(max(0.0, 1.0 - (comp_chars / orig_chars)), 6),
        )
        return CompressedArtifact(
            artifact_id=artifact_id,
            mode="smart_crusher",
            compressed_text=compressed_text,
            envelope=derived_env,
            source_taint=norm_taint,
            derived_taint=derived_env.context_taint,
            stats=stats,
            kept_line_indices=ordered_indices,
            metadata={"unique_templates": len(first_idx_for_template)},
        )

    def compress_code(
        self,
        source: str,
        symbols_to_keep: Sequence[str] | AbstractSet[str] | None = None,
        *,
        taint: TaintLevel = TaintLevel.TRUSTED_INTERNAL,
    ) -> CompressedArtifact:
        """Compress Python source code by keeping requested symbols and stubbing others."""
        norm_taint = TaintLevel(taint)
        artifact_id, raw_envelope = self._store_ccr(source, norm_taint)
        lines = source.splitlines()
        total_lines = len(lines)
        keep_set = set(symbols_to_keep) if symbols_to_keep is not None else None

        try:
            tree = ast.parse(source)
        except SyntaxError:
            # Fallback to SmartCrusher if source is not syntactically valid Python
            crushed = self.smart_crush(source, max_lines=max(min(total_lines, 80), 1), taint=norm_taint)
            crushed.mode = "code_compressor"
            return crushed

        out_lines: list[str] = []
        kept_indices: list[int] = []
        collapsed_count = 0
        priority_kept = 0

        def _append_verbatim(start_line: int, end_line: int) -> None:
            for line_no in range(start_line, end_line + 1):
                out_lines.append(lines[line_no - 1])
                kept_indices.append(line_no - 1)

        def _emit_fn_stub(
            fn_node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str
        ) -> None:
            nonlocal collapsed_count
            start_line = (
                min(d.lineno for d in fn_node.decorator_list)
                if fn_node.decorator_list
                else fn_node.lineno
            )
            end_line = fn_node.end_lineno or fn_node.lineno
            for dec in fn_node.decorator_list:
                out_lines.append(f"{indent}@{ast.unparse(dec)}")
            if fn_node.body and fn_node.body[0].lineno == fn_node.lineno:
                raw_line = lines[fn_node.lineno - 1]
                header_only = raw_line[: fn_node.body[0].col_offset].rstrip()
                out_lines.append(header_only)
                kept_indices.append(fn_node.lineno - 1)
            else:
                header_end = fn_node.body[0].lineno - 1 if fn_node.body else fn_node.lineno
                for line_no in range(fn_node.lineno, max(fn_node.lineno, header_end) + 1):
                    raw_line = lines[line_no - 1]
                    if line_no == header_end and raw_line.rstrip().endswith(":"):
                        out_lines.append(raw_line)
                        kept_indices.append(line_no - 1)
                        break
                    out_lines.append(raw_line)
                    kept_indices.append(line_no - 1)
            body_lines = max(end_line - start_line, 1)
            doc = ast.get_docstring(fn_node)
            if doc:
                first_line = doc.splitlines()[0].replace('"', "'")
                out_lines.append(f'{indent}    """{first_line}"""')
            out_lines.append(f"{indent}    ...  # [CCR compressed: {body_lines} lines]")
            collapsed_count += max(end_line - fn_node.lineno, 0)

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                cls_start = (
                    min(d.lineno for d in stmt.decorator_list)
                    if stmt.decorator_list
                    else stmt.lineno
                )
                cls_end = stmt.end_lineno or stmt.lineno
                if keep_set is not None and stmt.name in keep_set:
                    _append_verbatim(cls_start, cls_end)
                    priority_kept += cls_end - cls_start + 1
                    continue

                # Emit class header + docstring, then selectively keep or stub methods
                first_body_line = stmt.body[0].lineno if stmt.body else cls_end
                for line_no in range(cls_start, first_body_line):
                    out_lines.append(lines[line_no - 1])
                    kept_indices.append(line_no - 1)

                for member in stmt.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual = f"{stmt.name}.{member.name}"
                        if keep_set is not None and (
                            member.name in keep_set or qual in keep_set
                        ):
                            m_start = (
                                min(d.lineno for d in member.decorator_list)
                                if member.decorator_list
                                else member.lineno
                            )
                            m_end = member.end_lineno or member.lineno
                            _append_verbatim(m_start, m_end)
                            priority_kept += m_end - m_start + 1
                        else:
                            _emit_fn_stub(member, indent="    ")
                    else:
                        m_end = member.end_lineno or member.lineno
                        _append_verbatim(member.lineno, m_end)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_start = (
                    min(d.lineno for d in stmt.decorator_list)
                    if stmt.decorator_list
                    else stmt.lineno
                )
                fn_end = stmt.end_lineno or stmt.lineno
                if keep_set is not None and stmt.name in keep_set:
                    _append_verbatim(fn_start, fn_end)
                    priority_kept += fn_end - fn_start + 1
                else:
                    _emit_fn_stub(stmt, indent="")
            else:
                s_end = stmt.end_lineno or stmt.lineno
                _append_verbatim(stmt.lineno, s_end)

        compressed_text = "\n".join(out_lines)
        derived_env = raw_envelope.derive_output(
            {
                "artifact_id": artifact_id,
                "compressed_text": compressed_text,
                "source_taint": norm_taint.value,
            }
        )
        orig_chars = max(len(source), 1)
        comp_chars = len(compressed_text)
        stats = CompressionStats(
            original_lines=total_lines,
            compressed_lines=len(out_lines),
            original_chars=len(source),
            compressed_chars=comp_chars,
            deduplicated_lines=collapsed_count,
            preserved_priority_lines=priority_kept,
            line_compression_ratio=round(len(out_lines) / max(total_lines, 1), 6),
            char_compression_ratio=round(comp_chars / orig_chars, 6),
            space_savings_ratio=round(max(0.0, 1.0 - (comp_chars / orig_chars)), 6),
        )
        return CompressedArtifact(
            artifact_id=artifact_id,
            mode="code_compressor",
            compressed_text=compressed_text,
            envelope=derived_env,
            source_taint=norm_taint,
            derived_taint=derived_env.context_taint,
            stats=stats,
            kept_line_indices=kept_indices,
            metadata={"symbols_kept": sorted(keep_set) if keep_set is not None else []},
        )

    def align_kv_prefix(
        self,
        system_prefix: str,
        dynamic_tail: str,
        *,
        taint: TaintLevel = TaintLevel.UNTRUSTED_EXTERNAL,
    ) -> KVAlignedPrompt:
        """Canonicalize immutable system prefix + SHA-256 hash while segregating tainted tail."""
        tail_taint = TaintLevel(taint)
        canonical_prefix = _canonicalize_prefix(system_prefix)
        prefix_hash = hashlib.sha256(canonical_prefix.encode("utf-8")).hexdigest()

        prefix_envelope = ProvenanceEnvelope.tag_internal(
            {
                "system_prefix": canonical_prefix,
                "prefix_hash": prefix_hash,
            }
        )
        tail_envelope = ProvenanceEnvelope(
            payload={"dynamic_tail": dynamic_tail},
            field_taint={"dynamic_tail": tail_taint},
            context_taint=tail_taint,
        )
        combined_envelope = ProvenanceEnvelope(
            payload={
                "system_prefix": canonical_prefix,
                "prefix_hash": prefix_hash,
                "dynamic_tail": dynamic_tail,
            },
            field_taint={
                "system_prefix": TaintLevel.TRUSTED_INTERNAL,
                "prefix_hash": TaintLevel.TRUSTED_INTERNAL,
                "dynamic_tail": tail_taint,
            },
            context_taint=max_taint(TaintLevel.TRUSTED_INTERNAL, tail_taint),
        )
        return KVAlignedPrompt(
            canonical_prefix=canonical_prefix,
            prefix_hash=prefix_hash,
            dynamic_tail=dynamic_tail,
            prefix_taint=TaintLevel.TRUSTED_INTERNAL,
            tail_taint=tail_taint,
            segregated=True,
            prefix_envelope=prefix_envelope,
            tail_envelope=tail_envelope,
            combined_envelope=combined_envelope,
        )
