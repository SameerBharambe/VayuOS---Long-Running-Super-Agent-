"""Markdown skill playbooks (`skills/<name>/SKILL.md`) with strict path checks."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_FRONTMATTER_KEYS = frozenset({"name", "description", "allowed_plugins", "read_only"})


class SkillLoadError(ValueError):
    """Raised when a skill path is unsafe or its SKILL.md is invalid."""


class SkillDefinition(BaseModel):
    """One parsed Markdown skill playbook."""

    name: str
    description: str
    allowed_plugins: list[str] = Field(default_factory=list)
    read_only: bool = True
    instructions: str = ""
    path: str = ""


def default_skills_dir() -> Path:
    """Return the repository `skills/` directory."""
    return Path(__file__).resolve().parent.parent / "skills"


def _unquote(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def _parse_bool(raw: str) -> bool:
    lowered = _unquote(raw).lower()
    if lowered in {"true", "yes", "1"}:
        return True
    if lowered in {"false", "no", "0"}:
        return False
    raise SkillLoadError(f"Invalid boolean value in frontmatter: {raw!r}")


def _parse_plugins(raw: str) -> list[str]:
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    items = [_unquote(item) for item in value.split(",")]
    return list(dict.fromkeys(item for item in items if item))


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillLoadError("SKILL.md must start with a frontmatter block.")
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        raise SkillLoadError("SKILL.md frontmatter is not closed with '---'.")
    data: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise SkillLoadError(f"Invalid frontmatter line: {line!r}")
        key, value = line.split(":", 1)
        key = key.strip()
        if key not in _FRONTMATTER_KEYS:
            raise SkillLoadError(f"Unknown frontmatter key: {key!r}")
        data[key] = value.strip()
    return data, "\n".join(lines[end + 1 :]).strip()


def parse_skill_file(
    path: str | Path, *, skills_root: str | Path | None = None
) -> SkillDefinition:
    """Parse one SKILL.md file, rejecting any path outside `skills_root`."""
    root = (
        Path(skills_root) if skills_root is not None else default_skills_dir()
    ).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        raise SkillLoadError("Skill path escapes the skills directory.")
    if not resolved.is_file() or resolved.name != "SKILL.md":
        raise SkillLoadError(f"Not a skill file: {resolved}")
    data, body = _parse_frontmatter(resolved.read_text(encoding="utf-8"))
    name = _unquote(data.get("name", ""))
    description = _unquote(data.get("description", ""))
    if not _SKILL_NAME_RE.fullmatch(name):
        raise SkillLoadError(f"Invalid skill name: {name!r}")
    if name != resolved.parent.name:
        raise SkillLoadError(f"Skill name {name!r} does not match directory {resolved.parent.name!r}")
    if not description:
        raise SkillLoadError(f"Skill {name!r} has no description.")
    raw_read_only = data.get("read_only", "true")
    return SkillDefinition(
        name=name,
        description=description,
        allowed_plugins=_parse_plugins(data.get("allowed_plugins", "")),
        read_only=_parse_bool(raw_read_only),
        instructions=body,
        path=str(resolved.relative_to(root)),
    )


def _skill_file(root: Path, name: str) -> Path:
    if not _SKILL_NAME_RE.fullmatch(name):
        raise SkillLoadError(f"Invalid skill name: {name!r}")
    base = root.resolve()
    candidate = (base / name / "SKILL.md").resolve()
    if not candidate.is_relative_to(base) or candidate.parent.parent != base:
        raise SkillLoadError(f"Skill path escapes the skills directory: {name!r}")
    if not candidate.is_file():
        raise SkillLoadError(f"Unknown skill: {name!r}")
    return candidate


def load_skill(name: str, skills_dir: str | Path | None = None) -> SkillDefinition:
    """Load one named skill from `skills_dir` (default: repository `skills/`)."""
    root = Path(skills_dir) if skills_dir is not None else default_skills_dir()
    return parse_skill_file(_skill_file(root, name), skills_root=root)


def discover_skills(skills_dir: str | Path | None = None) -> list[SkillDefinition]:
    """Discover valid `skills/*/SKILL.md` files, skipping invalid entries."""
    root = Path(skills_dir) if skills_dir is not None else default_skills_dir()
    if not root.is_dir():
        return []
    base = root.resolve()
    skills: list[SkillDefinition] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not _SKILL_NAME_RE.fullmatch(entry.name):
            continue
        path = entry / "SKILL.md"
        if not path.is_file():
            continue
        try:
            skills.append(parse_skill_file(path, skills_root=base))
        except (OSError, SkillLoadError):
            continue
    return skills
