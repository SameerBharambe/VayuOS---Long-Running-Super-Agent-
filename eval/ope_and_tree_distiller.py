"""Off-policy evaluation (DM/DR/SNIPS), slice auditing, and depth-bounded tree distillation."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_SAFE_DEFAULT_PRIORITY: dict[str, int] = {
    "blocked_by_policy": 4,
    "escalate_human": 3,
    "tier1a_fast": 2,
    "silent_pass": 1,
}
_BLOCK_FLAG_FEATURES: tuple[str, ...] = (
    "policy_violation",
    "pii_exposure",
    "destructive_action",
)


@dataclass(slots=True)
class EpisodeRecord:
    """Logged interaction episode used for off-policy evaluation and tree distillation."""

    domain: str
    slice_name: str
    state_features: dict[str, float]
    action: str
    propensity: float
    resolved: bool
    human_pings: int
    human_overrode_or_opted_out: bool
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    candidate_action: str | None = None
    deterministic_reward: float | None = None
    legacy_recovered: bool | None = None
    enforcement: str = "allow"
    predicted_reward: float | None = None


@dataclass(frozen=True, slots=True)
class OPEEstimates:
    """Three-estimator off-policy evaluation values and effective sample size."""

    dm: float
    dr: float
    snips: float
    effective_sample_size: float


class OPEReport(BaseModel):
    """Gate report for 3-estimator OPE consensus and legacy recovery error."""

    dm_value: float
    dr_value: float
    snips_value: float
    baseline_value: float
    legacy_recovery_error: float = Field(ge=0.0, le=1.0)
    consensus_passed: bool
    recovery_gate_passed: bool
    passed: bool
    num_episodes: int = Field(ge=0)
    effective_sample_size: float = Field(ge=0.0)
    reasons: list[str] = Field(default_factory=list)


class SliceAuditResult(BaseModel):
    """Comparison between deterministic rules and candidate ML within a domain slice."""

    domain: str
    slice_name: str
    episode_count: int = Field(ge=1)
    deterministic_reward: float
    candidate_reward: float
    deterministic_beats_ml: bool
    recommended_controller: str


@dataclass(frozen=True, slots=True)
class DecisionTreeNode:
    """Pure-Python binary decision tree node."""

    feature: str | None = None
    threshold: float | None = None
    left: DecisionTreeNode | None = None
    right: DecisionTreeNode | None = None
    prediction: str | None = None
    samples: int = 0

    @property
    def is_leaf(self) -> bool:
        """Return True if this node is a terminal prediction leaf."""
        return self.prediction is not None

    def depth(self) -> int:
        """Return maximum edge depth of the subtree rooted at this node."""
        if self.is_leaf:
            return 0
        left_depth = self.left.depth() if self.left is not None else 0
        right_depth = self.right.depth() if self.right is not None else 0
        return 1 + max(left_depth, right_depth)

    def predict(self, features: dict[str, float]) -> str:
        """Predict an action label for a feature vector."""
        if self.prediction is not None:
            return self.prediction
        assert self.feature is not None and self.threshold is not None
        value = features.get(self.feature, 0.0)
        if value <= self.threshold:
            if self.left is not None:
                return self.left.predict(features)
        elif self.right is not None:
            return self.right.predict(features)
        return "escalate_human"


@dataclass(frozen=True, slots=True)
class ExportedTreeResult:
    """Metadata and generated code from guardrail-relabeled tree distillation."""

    tree: DecisionTreeNode
    max_depth_fitted: int
    code: str
    output_path: Path | None
    relabeled_block_count: int


def compute_asymmetric_reward(
    record: EpisodeRecord,
    *,
    resolved_weight: float = 1.0,
    ping_penalty: float = 0.25,
    override_penalty: float = 2.5,
) -> float:
    """Compute asymmetric reward penalizing human pings and overrides/opt-outs."""
    base = resolved_weight if record.resolved else -0.5
    pings_cost = ping_penalty * max(0, record.human_pings)
    override_cost = override_penalty if record.human_overrode_or_opted_out else 0.0
    return base - pings_cost - override_cost


def _resolve_target_actions(
    episodes: Sequence[EpisodeRecord],
    target_policy: Callable[[EpisodeRecord], str] | Sequence[str] | None,
) -> list[str]:
    if target_policy is None:
        return [ep.candidate_action if ep.candidate_action is not None else ep.action for ep in episodes]
    if callable(target_policy):
        return [target_policy(ep) for ep in episodes]
    if len(target_policy) != len(episodes):
        raise ValueError("target_policy sequence length must match episodes length.")
    return list(target_policy)


def estimate_dm_dr_snips(
    episodes: Sequence[EpisodeRecord],
    target_policy: Callable[[EpisodeRecord], str] | Sequence[str] | None = None,
    *,
    reward_fn: Callable[[EpisodeRecord], float] = compute_asymmetric_reward,
    min_propensity: float = 0.01,
) -> OPEEstimates:
    """Compute Direct Method (DM), Doubly Robust (DR), and SNIPS off-policy estimates."""
    if not episodes:
        raise ValueError("episodes must not be empty.")
    if min_propensity <= 0.0 or min_propensity > 1.0:
        raise ValueError("min_propensity must be in (0.0, 1.0].")

    target_actions = _resolve_target_actions(episodes, target_policy)
    rewards = [reward_fn(ep) for ep in episodes]

    slice_action_rewards: dict[tuple[str, str], list[float]] = defaultdict(list)
    action_rewards: dict[str, list[float]] = defaultdict(list)
    for ep, reward in zip(episodes, rewards, strict=True):
        slice_action_rewards[(ep.slice_name, ep.action)].append(reward)
        action_rewards[ep.action].append(reward)

    global_mean = sum(rewards) / len(rewards)

    def q_hat(ep: EpisodeRecord, action: str) -> float:
        if ep.predicted_reward is not None and action == (ep.candidate_action or ep.action):
            return ep.predicted_reward
        slice_vals = slice_action_rewards.get((ep.slice_name, action))
        if slice_vals:
            return sum(slice_vals) / len(slice_vals)
        act_vals = action_rewards.get(action)
        if act_vals:
            return sum(act_vals) / len(act_vals)
        return global_mean

    dm_terms: list[float] = []
    dr_terms: list[float] = []
    weights: list[float] = []

    for ep, reward, target_act in zip(episodes, rewards, target_actions, strict=True):
        propensity = min(1.0, max(min_propensity, ep.propensity))
        q_target = q_hat(ep, target_act)
        q_logged = q_hat(ep, ep.action)
        weight = (1.0 / propensity) if ep.action == target_act else 0.0

        dm_terms.append(q_target)
        dr_terms.append(q_target + weight * (reward - q_logged))
        weights.append(weight)

    n = float(len(episodes))
    dm_value = sum(dm_terms) / n
    dr_value = sum(dr_terms) / n

    weight_sum = sum(weights)
    if weight_sum > 0.0:
        snips_value = sum(w * r for w, r in zip(weights, rewards, strict=True)) / weight_sum
        weight_sq_sum = sum(w * w for w in weights)
        ess = (weight_sum * weight_sum) / weight_sq_sum if weight_sq_sum > 0.0 else 0.0
    else:
        snips_value = dm_value
        ess = 0.0

    return OPEEstimates(
        dm=dm_value,
        dr=dr_value,
        snips=snips_value,
        effective_sample_size=ess,
    )


def verify_three_estimator_ope_gate(
    episodes: Sequence[EpisodeRecord],
    target_policy: Callable[[EpisodeRecord], str] | Sequence[str] | None = None,
    *,
    baseline_value: float | None = None,
    legacy_recovery_error: float | None = None,
    max_legacy_recovery_error: float = 0.03,
    min_margin: float = 0.0,
    max_estimator_spread: float = 0.75,
    reward_fn: Callable[[EpisodeRecord], float] = compute_asymmetric_reward,
) -> OPEReport:
    """Enforce DM/DR/SNIPS consensus above baseline and < 3% legacy recovery error."""
    if not episodes:
        return OPEReport(
            dm_value=0.0,
            dr_value=0.0,
            snips_value=0.0,
            baseline_value=0.0 if baseline_value is None else baseline_value,
            legacy_recovery_error=1.0,
            consensus_passed=False,
            recovery_gate_passed=False,
            passed=False,
            num_episodes=0,
            effective_sample_size=0.0,
            reasons=["empty_episodes"],
        )

    target_actions = _resolve_target_actions(episodes, target_policy)
    estimates = estimate_dm_dr_snips(episodes, target_actions, reward_fn=reward_fn)
    effective_baseline = (
        sum(reward_fn(ep) for ep in episodes) / len(episodes)
        if baseline_value is None
        else baseline_value
    )

    reasons: list[str] = []
    threshold = effective_baseline + min_margin
    if estimates.dm < threshold:
        reasons.append(f"dm_below_baseline ({estimates.dm:.4f} < {threshold:.4f})")
    if estimates.dr < threshold:
        reasons.append(f"dr_below_baseline ({estimates.dr:.4f} < {threshold:.4f})")
    if estimates.snips < threshold:
        reasons.append(f"snips_below_baseline ({estimates.snips:.4f} < {threshold:.4f})")

    spread = max(estimates.dm, estimates.dr, estimates.snips) - min(
        estimates.dm, estimates.dr, estimates.snips
    )
    if spread > max_estimator_spread:
        reasons.append(f"estimator_spread_exceeded ({spread:.4f} > {max_estimator_spread:.4f})")

    consensus_passed = (
        estimates.dm >= threshold
        and estimates.dr >= threshold
        and estimates.snips >= threshold
        and spread <= max_estimator_spread
    )

    if legacy_recovery_error is not None:
        if not 0.0 <= legacy_recovery_error <= 1.0:
            raise ValueError("legacy_recovery_error must be in [0.0, 1.0].")
        computed_recovery_error = legacy_recovery_error
    else:
        legacy_resolved = [
            (ep, target_act)
            for ep, target_act in zip(episodes, target_actions, strict=True)
            if ep.resolved and not ep.human_overrode_or_opted_out
        ]
        if not legacy_resolved:
            computed_recovery_error = 0.0
        else:
            missed = 0
            for ep, target_act in legacy_resolved:
                if ep.legacy_recovered is not None:
                    if not ep.legacy_recovered:
                        missed += 1
                elif target_act == "blocked_by_policy" or (
                    ep.action in {"silent_pass", "tier1a_fast"}
                    and target_act == "escalate_human"
                ):
                    missed += 1
            computed_recovery_error = missed / len(legacy_resolved)

    recovery_gate_passed = computed_recovery_error < max_legacy_recovery_error
    if not recovery_gate_passed:
        reasons.append(
            f"legacy_recovery_error_exceeded ({computed_recovery_error:.4f} >= {max_legacy_recovery_error:.4f})"
        )

    return OPEReport(
        dm_value=estimates.dm,
        dr_value=estimates.dr,
        snips_value=estimates.snips,
        baseline_value=effective_baseline,
        legacy_recovery_error=computed_recovery_error,
        consensus_passed=consensus_passed,
        recovery_gate_passed=recovery_gate_passed,
        passed=consensus_passed and recovery_gate_passed,
        num_episodes=len(episodes),
        effective_sample_size=estimates.effective_sample_size,
        reasons=reasons,
    )


def audit_domain_slices(
    episodes: Sequence[EpisodeRecord],
    target_policy: Callable[[EpisodeRecord], str] | Sequence[str] | None = None,
    *,
    reward_fn: Callable[[EpisodeRecord], float] = compute_asymmetric_reward,
    min_samples: int = 1,
) -> list[SliceAuditResult]:
    """Identify domain slices where deterministic rules outperform candidate ML."""
    if not episodes:
        return []

    target_actions = _resolve_target_actions(episodes, target_policy)
    grouped: dict[tuple[str, str], list[tuple[EpisodeRecord, str]]] = defaultdict(list)
    for ep, target_act in zip(episodes, target_actions, strict=True):
        grouped[(ep.domain, ep.slice_name)].append((ep, target_act))

    results: list[SliceAuditResult] = []
    for (domain, slice_name), items in sorted(grouped.items()):
        if len(items) < min_samples:
            continue
        slice_eps = [ep for ep, _ in items]
        slice_targets = [act for _, act in items]

        det_explicit = [ep.deterministic_reward for ep in slice_eps if ep.deterministic_reward is not None]
        if det_explicit:
            deterministic_reward = sum(det_explicit) / len(det_explicit)
        else:
            deterministic_reward = sum(reward_fn(ep) for ep in slice_eps) / len(slice_eps)

        candidate_reward = estimate_dm_dr_snips(
            slice_eps, slice_targets, reward_fn=reward_fn
        ).dr

        det_wins = deterministic_reward > candidate_reward
        results.append(
            SliceAuditResult(
                domain=domain,
                slice_name=slice_name,
                episode_count=len(slice_eps),
                deterministic_reward=deterministic_reward,
                candidate_reward=candidate_reward,
                deterministic_beats_ml=det_wins,
                recommended_controller="deterministic_rules" if det_wins else "candidate_ml",
            )
        )
    return results


def _gini_impurity(labels: Sequence[str]) -> float:
    total = len(labels)
    if total == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


def _majority_label(labels: Sequence[str]) -> str:
    counts = Counter(labels)
    return max(
        counts.keys(),
        key=lambda lbl: (counts[lbl], _SAFE_DEFAULT_PRIORITY.get(lbl, 0), lbl),
    )


def _fit_decision_tree(
    samples: Sequence[tuple[dict[str, float], str]],
    feature_names: Sequence[str],
    *,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
) -> DecisionTreeNode:
    labels = [label for _, label in samples]
    if depth >= max_depth or len(samples) < max(2, min_samples_leaf * 2) or len(set(labels)) <= 1:
        return DecisionTreeNode(prediction=_majority_label(labels), samples=len(samples))

    parent_gini = _gini_impurity(labels)
    best_gain = 0.0
    best_feature: str | None = None
    best_threshold: float | None = None
    best_left: list[tuple[dict[str, float], str]] = []
    best_right: list[tuple[dict[str, float], str]] = []
    total = float(len(samples))

    for feature in feature_names:
        values = sorted({feats.get(feature, 0.0) for feats, _ in samples})
        if len(values) < 2:
            continue
        for idx in range(len(values) - 1):
            threshold = (values[idx] + values[idx + 1]) / 2.0
            left_part: list[tuple[dict[str, float], str]] = []
            right_part: list[tuple[dict[str, float], str]] = []
            for feats, lbl in samples:
                if feats.get(feature, 0.0) <= threshold:
                    left_part.append((feats, lbl))
                else:
                    right_part.append((feats, lbl))
            if len(left_part) < min_samples_leaf or len(right_part) < min_samples_leaf:
                continue
            weighted_gini = (
                (len(left_part) / total) * _gini_impurity([lbl for _, lbl in left_part])
                + (len(right_part) / total) * _gini_impurity([lbl for _, lbl in right_part])
            )
            gain = parent_gini - weighted_gini
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold
                best_left = left_part
                best_right = right_part

    if best_feature is None or best_threshold is None:
        return DecisionTreeNode(prediction=_majority_label(labels), samples=len(samples))

    return DecisionTreeNode(
        feature=best_feature,
        threshold=best_threshold,
        left=_fit_decision_tree(
            best_left,
            feature_names,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
        ),
        right=_fit_decision_tree(
            best_right,
            feature_names,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
        ),
        samples=len(samples),
    )


def _emit_tree_lines(node: DecisionTreeNode, indent: int) -> list[str]:
    pad = " " * indent
    if node.prediction is not None:
        return [f"{pad}return {node.prediction!r}"]
    assert node.feature is not None and node.threshold is not None
    lines = [f"{pad}if features.get({node.feature!r}, 0.0) <= {node.threshold:.8f}:"]
    if node.left is not None:
        lines.extend(_emit_tree_lines(node.left, indent + 4))
    else:
        lines.append(f"{pad}    return 'escalate_human'")
    if node.right is not None:
        lines.extend(_emit_tree_lines(node.right, indent))
    else:
        lines.append(f"{pad}return 'escalate_human'")
    return lines


def _render_standalone_policy_code(tree: DecisionTreeNode, max_depth: int) -> str:
    body_lines = _emit_tree_lines(tree, indent=4)
    lines = [
        '"""Auto-distilled dependency-free < 1 ms Stage 1 routing policy tree."""',
        "",
        "from __future__ import annotations",
        "",
        "STAGE1_ACTIONS: tuple[str, ...] = (",
        '    "silent_pass",',
        '    "escalate_human",',
        '    "tier1a_fast",',
        '    "blocked_by_policy",',
        ")",
        f"TREE_MAX_DEPTH: int = {max_depth}",
        "",
        "",
        "def predict_stage1_action(features: dict[str, float]) -> str:",
        '    """Predict Stage 1 action with inherited enforcement: block guardrails."""',
        "    if (",
        '        features.get("policy_violation", 0.0) >= 0.5',
        '        or features.get("pii_exposure", 0.0) >= 0.5',
        '        or features.get("destructive_action", 0.0) >= 0.5',
        "    ):",
        '        return "blocked_by_policy"',
        *body_lines,
        "",
    ]
    return "\n".join(lines)


def export_guardrail_relabeled_tree(
    episodes: Sequence[EpisodeRecord],
    output_path: Path | str | None = None,
    *,
    max_depth: int = 8,
    min_samples_leaf: int = 1,
    feature_names: Sequence[str] | None = None,
    blocked_slices: set[tuple[str, str]] | None = None,
) -> ExportedTreeResult:
    """Fit a depth-bounded (<= 10) tree inheriting block rules and export standalone code."""
    if not episodes:
        raise ValueError("episodes must not be empty.")
    if not 1 <= max_depth <= 10:
        raise ValueError("max_depth must be between 1 and 10.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be at least 1.")

    resolved_features = (
        sorted({key for ep in episodes for key in ep.state_features})
        if feature_names is None
        else list(feature_names)
    )

    relabeled_samples: list[tuple[dict[str, float], str]] = []
    relabeled_block_count = 0
    for ep in episodes:
        has_block_flag = any(ep.state_features.get(flag, 0.0) >= 0.5 for flag in _BLOCK_FLAG_FEATURES)
        in_blocked_slice = blocked_slices is not None and (ep.domain, ep.slice_name) in blocked_slices
        if ep.enforcement.strip().lower() == "block" or has_block_flag or in_blocked_slice:
            label = "blocked_by_policy"
            relabeled_block_count += 1
        else:
            label = ep.candidate_action if ep.candidate_action is not None else ep.action
        relabeled_samples.append((dict(ep.state_features), label))

    tree = _fit_decision_tree(
        relabeled_samples,
        resolved_features,
        depth=0,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    code = _render_standalone_policy_code(tree, max_depth=max_depth)
    ast.parse(code)

    written_path: Path | None = None
    if output_path is not None:
        written_path = Path(output_path)
        written_path.parent.mkdir(parents=True, exist_ok=True)
        written_path.write_text(code, encoding="utf-8")

    return ExportedTreeResult(
        tree=tree,
        max_depth_fitted=tree.depth(),
        code=code,
        output_path=written_path,
        relabeled_block_count=relabeled_block_count,
    )
