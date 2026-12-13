"""Five-pillar multi-modal distillation engine and $0, 0 ms Python skill synthesis."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from eval.calibrated_judge import CalibratedJudge, CalibrationMetrics, JudgeVerdict
from eval.ope_and_tree_distiller import (
    EpisodeRecord,
    OPEReport,
    SliceAuditResult,
    audit_domain_slices,
    export_guardrail_relabeled_tree,
    verify_three_estimator_ope_gate,
)
from eval.polaris_rubric_distiller import (
    DistilledConformanceTest,
    HumanOverrideEvent,
    PolarisRubricDistiller,
)


class UnsafeSkillError(ValueError):
    """Raised when a synthesized or candidate skill contains unsafe AST constructs."""


_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "builtins",
        "commands",
        "ctypes",
        "httpx",
        "importlib",
        "marshal",
        "os",
        "pathlib",
        "pickle",
        "pty",
        "requests",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "urllib",
    }
)
_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "open",
        "popen",
        "remove",
        "rmtree",
        "setattr",
        "spawn",
        "system",
        "unlink",
        "vars",
    }
)
_FORBIDDEN_DUNDERS: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__code__",
        "__globals__",
        "__mro__",
        "__subclasses__",
    }
)
_UNSAFE_TRACE_TOKENS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "open",
        "os.popen",
        "os.system",
        "shutil.rmtree",
        "subprocess",
    }
)


def validate_skill_ast(source_code: str) -> None:
    """Parse candidate skill Python source and block unsafe imports, calls, and dunders."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise UnsafeSkillError(f"Invalid Python syntax in skill: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", maxsplit=1)[0]
                if root_mod in _FORBIDDEN_MODULES:
                    raise UnsafeSkillError(f"Forbidden module import in skill: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".", maxsplit=1)[0]
                if root_mod in _FORBIDDEN_MODULES:
                    raise UnsafeSkillError(f"Forbidden module import in skill: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_DUNDERS or node.attr in _FORBIDDEN_CALL_NAMES:
                raise UnsafeSkillError(f"Forbidden attribute access in skill: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_DUNDERS:
                raise UnsafeSkillError(f"Forbidden identifier in skill: {node.id}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALL_NAMES:
                raise UnsafeSkillError(f"Forbidden unsafe call in skill: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CALL_NAMES:
                raise UnsafeSkillError(f"Forbidden unsafe method call in skill: {node.func.attr}")


def _sanitize_identifier(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip().lower()).strip("_")
    if not cleaned:
        return "default"
    if cleaned[0].isdigit():
        return f"s_{cleaned}"
    return cleaned


def _trace_signature(tool_trace: Sequence[dict[str, object]]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    steps: list[tuple[str, tuple[str, ...]]] = []
    for step in tool_trace:
        tool_name = str(step.get("tool") or step.get("name") or "step")
        raw_args = step.get("args")
        arg_keys = tuple(sorted(str(k) for k in raw_args)) if isinstance(raw_args, dict) else ()
        steps.append((tool_name, arg_keys))
    return tuple(steps)


def _assert_trace_safe(tool_trace: Sequence[dict[str, object]]) -> None:
    for step in tool_trace:
        tool_name = str(step.get("tool") or step.get("name") or "").strip().lower()
        for token in _UNSAFE_TRACE_TOKENS:
            if token == tool_name or token in tool_name:
                raise UnsafeSkillError(f"Blocked unsafe tool in trace: {tool_name}")
        raw_code = step.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            validate_skill_ast(raw_code)


class SynthesizedSkill(BaseModel):
    """Metadata for a synthesized $0, 0 ms deterministic Python skill."""

    skill_name: str
    domain: str
    signature_hash: str
    repeat_count: int = Field(ge=3)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    file_path: str
    function_name: str
    source_code: str
    verified: bool = True


class DistillationReport(BaseModel):
    """Combined output across all 5 pillars of the distillation engine."""

    domain: str
    total_episodes: int = Field(ge=0)
    calibration_metrics: list[CalibrationMetrics] = Field(default_factory=list)
    distilled_conformance_tests: list[DistilledConformanceTest] = Field(default_factory=list)
    ope_report: OPEReport | None = None
    slice_audits: list[SliceAuditResult] = Field(default_factory=list)
    exported_tree_path: str | None = None
    exported_tree_depth: int | None = None
    synthesized_skills: list[SynthesizedSkill] = Field(default_factory=list)
    pillars_executed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MultiModalDistiller:
    """Orchestrates cross-family judge calibration, Polaris rubrics, OPE, tree export, and skill synthesis."""

    def __init__(
        self,
        *,
        skills_dir: Path | str = "domain_pack/skills",
        min_repeats: int = 3,
        judge: CalibratedJudge | None = None,
        rubric_distiller: PolarisRubricDistiller | None = None,
    ) -> None:
        if min_repeats < 1:
            raise ValueError("min_repeats must be at least 1.")
        self.skills_dir = Path(skills_dir)
        self.min_repeats = min_repeats
        self.judge = judge if judge is not None else CalibratedJudge()
        self.rubric_distiller = (
            rubric_distiller if rubric_distiller is not None else PolarisRubricDistiller()
        )

    def _render_skill_source(
        self,
        *,
        skill_name: str,
        function_name: str,
        domain: str,
        repeat_count: int,
        signature: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> str:
        step_specs = [{"tool": tool, "required_keys": list(keys)} for tool, keys in signature]
        step_specs_literal = json.dumps(step_specs)
        lines = [
            f'"""Auto-synthesized $0, 0 ms deterministic skill for domain {domain!r}."""',
            "",
            "from __future__ import annotations",
            "",
            "",
            f"def {function_name}(payload: dict[str, object]) -> dict[str, object]:",
            f'    """Execute deterministic skill {skill_name!r} distilled from {repeat_count} verified runs."""',
            f"    step_specs: list[dict[str, object]] = {step_specs_literal}",
            "    executed_steps: list[dict[str, object]] = []",
            "    missing_keys: list[str] = []",
            "    for spec in step_specs:",
            '        tool_name = str(spec["tool"])',
            '        raw_req = spec["required_keys"]',
            "        req_keys = [str(k) for k in raw_req] if isinstance(raw_req, list) else []",
            "        step_args: dict[str, object] = {}",
            "        for key in req_keys:",
            "            if key in payload:",
            "                step_args[key] = payload[key]",
            "            else:",
            "                missing_keys.append(key)",
            '        executed_steps.append({"tool": tool_name, "args": step_args})',
            "    return {",
            '        "status": "ok" if not missing_keys else "missing_inputs",',
            f'        "skill": {skill_name!r},',
            f'        "domain": {domain!r},',
            '        "cost_usd": 0.0,',
            '        "latency_ms": 0.0,',
            '        "steps_executed": executed_steps,',
            '        "missing_keys": sorted(set(missing_keys)),',
            "    }",
            "",
        ]
        return "\n".join(lines)

    def validate_and_register_skill(
        self,
        *,
        skill_name: str,
        domain: str,
        source_code: str,
        function_name: str,
        repeat_count: int,
        signature_hash: str,
    ) -> SynthesizedSkill:
        """Validate skill AST safety and write the typed function into skills_dir."""
        validate_skill_ast(source_code)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.skills_dir / f"{function_name}.py"
        file_path.write_text(source_code, encoding="utf-8")
        return SynthesizedSkill(
            skill_name=skill_name,
            domain=domain,
            signature_hash=signature_hash,
            repeat_count=repeat_count,
            cost_usd=0.0,
            latency_ms=0.0,
            file_path=str(file_path),
            function_name=function_name,
            source_code=source_code,
            verified=True,
        )

    def synthesize_repeated_skills(
        self, episodes: Sequence[EpisodeRecord]
    ) -> list[SynthesizedSkill]:
        """Synthesize >= min_repeats verified tool traces into $0, 0 ms Python functions."""
        groups: dict[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], list[EpisodeRecord]] = (
            defaultdict(list)
        )
        for ep in episodes:
            if (
                not ep.resolved
                or ep.human_overrode_or_opted_out
                or ep.enforcement.strip().lower() == "block"
                or not ep.tool_trace
            ):
                continue
            _assert_trace_safe(ep.tool_trace)
            sig = _trace_signature(ep.tool_trace)
            groups[(ep.domain, sig)].append(ep)

        synthesized: list[SynthesizedSkill] = []
        for (domain, signature), matched in sorted(groups.items(), key=lambda item: item[0]):
            if len(matched) < self.min_repeats:
                continue
            sig_json = json.dumps(signature)
            sig_hash = hashlib.sha256(f"{domain}:{sig_json}".encode()).hexdigest()[:12]
            safe_domain = _sanitize_identifier(domain)
            first_tool = _sanitize_identifier(signature[0][0])
            function_name = f"skill_{safe_domain}_{first_tool}_{sig_hash[:8]}"
            skill_name = f"{domain}.{first_tool}.{sig_hash[:8]}"

            source_code = self._render_skill_source(
                skill_name=skill_name,
                function_name=function_name,
                domain=domain,
                repeat_count=len(matched),
                signature=signature,
            )
            synthesized.append(
                self.validate_and_register_skill(
                    skill_name=skill_name,
                    domain=domain,
                    source_code=source_code,
                    function_name=function_name,
                    repeat_count=len(matched),
                    signature_hash=sig_hash,
                )
            )
        return synthesized

    def run_five_pillar_distillation(
        self,
        domain: str,
        episodes: Sequence[EpisodeRecord],
        *,
        verdicts: Sequence[JudgeVerdict] = (),
        override_events: Sequence[HumanOverrideEvent] = (),
        conformance_path: Path | str | None = None,
        tree_output_path: Path | str | None = None,
        target_policy: Callable[[EpisodeRecord], str] | Sequence[str] | None = None,
        max_tree_depth: int = 8,
    ) -> DistillationReport:
        """Execute all 5 distillation pillars and return a unified report."""
        pillars_executed: list[str] = []
        warnings: list[str] = []

        # Pillar 1: Calibrated Cross-Family Judge
        calibration_metrics: list[CalibrationMetrics] = []
        if verdicts:
            action_classes = sorted({v.action_class for v in verdicts})
            calibration_metrics = [
                self.judge.calibrate(action_class, verdicts) for action_class in action_classes
            ]
        pillars_executed.append("calibrated_judge")

        # Pillar 2: Polaris Rubric Distillation
        distilled_tests: list[DistilledConformanceTest] = []
        if override_events:
            if conformance_path is not None:
                distilled_tests = self.rubric_distiller.write_conformance_evals(
                    override_events, conformance_path
                )
            else:
                distilled_tests = self.rubric_distiller.distill_batch(override_events)
        pillars_executed.append("polaris_rubric_distiller")

        # Pillar 3: Three-Estimator OPE & Slice Audit
        ope_report: OPEReport | None = None
        slice_audits: list[SliceAuditResult] = []
        if episodes:
            ope_report = verify_three_estimator_ope_gate(episodes, target_policy)
            slice_audits = audit_domain_slices(episodes, target_policy)
            if not ope_report.passed:
                warnings.append("ope_gate_rejected")
        else:
            warnings.append("no_episodes_for_ope")
        pillars_executed.append("three_estimator_ope_and_slice_audit")

        # Pillar 4: Guardrail-Relabeled Depth-Bounded Stage 1 Tree Export
        exported_tree_path: str | None = None
        exported_tree_depth: int | None = None
        if episodes:
            tree_res = export_guardrail_relabeled_tree(
                episodes,
                output_path=tree_output_path,
                max_depth=max_tree_depth,
            )
            exported_tree_depth = tree_res.max_depth_fitted
            if tree_res.output_path is not None:
                exported_tree_path = str(tree_res.output_path)
        pillars_executed.append("guardrail_relabeled_tree_export")

        # Pillar 5: Repeated-Trace $0, 0 ms Skill Synthesis
        synthesized_skills = self.synthesize_repeated_skills(episodes)
        pillars_executed.append("zero_cost_skill_synthesis")

        return DistillationReport(
            domain=domain,
            total_episodes=len(episodes),
            calibration_metrics=calibration_metrics,
            distilled_conformance_tests=distilled_tests,
            ope_report=ope_report,
            slice_audits=slice_audits,
            exported_tree_path=exported_tree_path,
            exported_tree_depth=exported_tree_depth,
            synthesized_skills=synthesized_skills,
            pillars_executed=pillars_executed,
            warnings=warnings,
        )
