"""Zero-dependency RTK-style compression for verbose tool outputs before model calls."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

DEFAULT_MAX_CHARS = 4000
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_MAX_MARKER_RESERVE = 40


class TokenSaverStats(BaseModel):
    """Character-level savings produced by one compression pass."""

    original_chars: int = Field(default=0, ge=0)
    compressed_chars: int = Field(default=0, ge=0)
    saved_pct: float = 0.0


def _build_stats(original: str, compressed: str) -> TokenSaverStats:
    original_chars = len(original)
    compressed_chars = len(compressed)
    if original_chars == 0:
        return TokenSaverStats()
    saved_pct = round((1.0 - (compressed_chars / original_chars)) * 100.0, 2)
    return TokenSaverStats(
        original_chars=original_chars,
        compressed_chars=compressed_chars,
        saved_pct=max(0.0, saved_pct),
    )


def _char_window(joined: str, max_chars: int, marker: str) -> str:
    """Split joined text into a head + tail character window around marker."""
    room = max(max_chars - len(marker) - 2, 0)
    if room <= 0:
        return marker[:max_chars]
    head_budget = room // 2
    tail_budget = room - head_budget
    if tail_budget <= 0:
        return f"{joined[:head_budget]}\n{marker}"[:max_chars]
    return f"{joined[:head_budget]}\n{marker}\n{joined[-tail_budget:]}"


def _trim_head_tail(lines: list[str], max_chars: int) -> str:
    """Keep whole head and tail lines around a clear `[truncated N lines]` marker."""
    marker_min = "[truncated 1 lines]"
    joined = "\n".join(lines)
    if max_chars <= len(marker_min) + 2:
        return _char_window(joined, max_chars, "[truncated]")

    usable = max(max_chars - _MAX_MARKER_RESERVE, 2)
    head_budget = int(usable * 0.6)
    tail_budget = usable - head_budget

    head_lines: list[str] = []
    used = 0
    head_end = 0
    while head_end < len(lines):
        line = lines[head_end]
        extra = len(line) + (1 if head_lines else 0)
        if used + extra > head_budget:
            break
        head_lines.append(line)
        used += extra
        head_end += 1
    if head_end == 0 and lines:
        head_text = lines[0][:head_budget]
        head_end = 1
    else:
        head_text = "\n".join(head_lines)

    tail_lines: list[str] = []
    used_tail = 0
    tail_start = len(lines)
    while tail_start > head_end:
        line = lines[tail_start - 1]
        extra = len(line) + (1 if tail_lines else 0)
        if used_tail + extra > tail_budget:
            break
        tail_lines.insert(0, line)
        used_tail += extra
        tail_start -= 1
    if tail_start == len(lines) and tail_start > head_end:
        tail_text = lines[-1][-tail_budget:]
        tail_start = len(lines) - 1
    else:
        tail_text = "\n".join(tail_lines)

    omitted = tail_start - head_end
    if omitted <= 0:
        return _char_window(joined, max_chars, marker_min)
    marker = f"[truncated {omitted} lines]"
    candidate = f"{head_text}\n{marker}\n{tail_text}"
    if len(candidate) > max_chars:
        return _char_window(joined, max_chars, marker)
    return candidate


def compress_tool_output(
    text: str, *, max_chars: int = DEFAULT_MAX_CHARS
) -> tuple[str, TokenSaverStats]:
    """Compress verbose tool output deterministically while keeping head and tail context.

    Steps: strip ANSI escape codes, normalize newlines, collapse blank-line runs,
    deduplicate consecutive identical lines with `[xN]` markers, then trim oversized
    output to a head + tail window with a `[truncated N lines]` marker.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    if not text:
        return "", TokenSaverStats()

    cleaned = _ANSI_ESCAPE_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    raw_lines = [line.rstrip() for line in cleaned.split("\n")]

    collapsed: list[str] = []
    blank_run = 0
    for line in raw_lines:
        if line.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
            continue
        blank_run = 0
        collapsed.append(line)
    while collapsed and collapsed[0] == "":
        collapsed.pop(0)
    while collapsed and collapsed[-1] == "":
        collapsed.pop()

    deduped: list[str] = []
    index = 0
    while index < len(collapsed):
        line = collapsed[index]
        if line == "":
            deduped.append("")
            index += 1
            continue
        run = 1
        while index + run < len(collapsed) and collapsed[index + run] == line:
            run += 1
        deduped.append(f"{line} [x{run}]" if run > 1 else line)
        index += run

    result = "\n".join(deduped)
    if len(result) > max_chars:
        result = _trim_head_tail(deduped, max_chars)
    return result, _build_stats(text, result)
