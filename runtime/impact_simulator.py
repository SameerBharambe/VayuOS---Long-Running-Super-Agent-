"""Counterfactual world simulator pricing fatigue and override risk with conformal intervals."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, Field

_DEFAULT_RESIDUALS: tuple[float, ...] = (
    0.04,
    0.07,
    0.10,
    0.12,
    0.15,
    0.18,
    0.20,
    0.22,
    0.25,
    0.30,
)


class CandidateAction(BaseModel):
    """Candidate runtime action evaluated prior to execution."""

    action_id: str
    action_type: str
    domain: str = "default"
    base_reward: float
    ping_delta: int = Field(default=0, ge=0)
    uncertainty: float = Field(default=0.1, ge=0.0, le=1.0)
    recent_human_pings: int = Field(default=0, ge=0)
    historical_override_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    historical_opt_out_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    context_features: dict[str, float] = Field(default_factory=dict)


class SimulationPrediction(BaseModel):
    """Counterfactual impact estimate with calibrated split-conformal bounds."""

    action_id: str
    expected_return: float
    fatigue_risk: float = Field(ge=0.0, le=1.0)
    opt_out_probability: float = Field(ge=0.0, le=1.0)
    conformal_lower: float
    conformal_upper: float
    calibration_quantile: float = Field(ge=0.0)
    alpha: float = Field(gt=0.0, lt=1.0)
    recommend_execute: bool
    rationale: str


class ImpactSimulator:
    """Prices human fatigue, override risk, and opt-out probability with conformal bounds."""

    def __init__(
        self,
        calibration_residuals: Sequence[float] | None = None,
        *,
        alpha: float = 0.10,
        ping_cost: float = 0.25,
        override_cost: float = 2.0,
        opt_out_cost: float = 4.0,
        fatigue_cost: float = 0.50,
        max_fatigue_risk: float = 0.55,
        max_opt_out_probability: float = 0.18,
        min_conformal_lower: float = 0.0,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0.0 and 1.0.")
        raw_residuals = (
            list(_DEFAULT_RESIDUALS)
            if calibration_residuals is None
            else [abs(float(r)) for r in calibration_residuals]
        )
        if not raw_residuals:
            raise ValueError("calibration_residuals must not be empty.")
        self.alpha = alpha
        self.ping_cost = ping_cost
        self.override_cost = override_cost
        self.opt_out_cost = opt_out_cost
        self.fatigue_cost = fatigue_cost
        self.max_fatigue_risk = max_fatigue_risk
        self.max_opt_out_probability = max_opt_out_probability
        self.min_conformal_lower = min_conformal_lower
        self._sorted_residuals = sorted(raw_residuals)

    @property
    def conformal_quantile(self) -> float:
        """Finite-sample split-conformal (1 - alpha) residual quantile."""
        n = len(self._sorted_residuals)
        rank = min(n, max(1, math.ceil((n + 1) * (1.0 - self.alpha))))
        return self._sorted_residuals[rank - 1]

    def fit_residuals(
        self, y_true: Sequence[float], y_pred: Sequence[float]
    ) -> float:
        """Calibrate conformal quantile from observed vs predicted return pairs."""
        if len(y_true) != len(y_pred) or not y_true:
            raise ValueError("y_true and y_pred must be non-empty and equal length.")
        self._sorted_residuals = sorted(
            abs(float(actual) - float(pred))
            for actual, pred in zip(y_true, y_pred, strict=True)
        )
        return self.conformal_quantile

    def simulate(self, action: CandidateAction) -> SimulationPrediction:
        """Estimate counterfactual return, fatigue/opt-out risk, and conformal interval."""
        total_pings = action.recent_human_pings + action.ping_delta
        fatigue_risk = min(
            1.0,
            max(0.0, 0.12 * float(total_pings) + 0.30 * action.uncertainty),
        )
        opt_out_probability = min(
            1.0,
            max(
                0.0,
                0.50 * action.historical_opt_out_rate
                + 0.35 * fatigue_risk
                + 0.25 * action.historical_override_rate,
            ),
        )

        expected_return = (
            action.base_reward
            - (self.ping_cost * float(action.ping_delta))
            - (self.override_cost * action.historical_override_rate)
            - (self.opt_out_cost * opt_out_probability)
            - (self.fatigue_cost * fatigue_risk)
        )

        quantile = self.conformal_quantile
        half_width = quantile * (1.0 + action.uncertainty)
        conformal_lower = expected_return - half_width
        conformal_upper = expected_return + half_width

        reasons: list[str] = []
        if conformal_lower < self.min_conformal_lower:
            reasons.append(
                f"conformal_lower {conformal_lower:.4f} < {self.min_conformal_lower:.4f}"
            )
        if fatigue_risk > self.max_fatigue_risk:
            reasons.append(f"fatigue_risk {fatigue_risk:.4f} > {self.max_fatigue_risk:.4f}")
        if opt_out_probability > self.max_opt_out_probability:
            reasons.append(
                f"opt_out_probability {opt_out_probability:.4f} > {self.max_opt_out_probability:.4f}"
            )

        recommend_execute = not reasons
        rationale = "approved" if recommend_execute else "; ".join(reasons)

        return SimulationPrediction(
            action_id=action.action_id,
            expected_return=expected_return,
            fatigue_risk=fatigue_risk,
            opt_out_probability=opt_out_probability,
            conformal_lower=conformal_lower,
            conformal_upper=conformal_upper,
            calibration_quantile=quantile,
            alpha=self.alpha,
            recommend_execute=recommend_execute,
            rationale=rationale,
        )

    def simulate_batch(
        self, actions: Sequence[CandidateAction]
    ) -> list[SimulationPrediction]:
        """Simulate a batch of candidate actions."""
        return [self.simulate(action) for action in actions]

    def select_best_action(
        self, actions: Sequence[CandidateAction]
    ) -> SimulationPrediction | None:
        """Return the highest-lower-bound recommended action, or None if all are rejected."""
        predictions = [pred for pred in self.simulate_batch(actions) if pred.recommend_execute]
        if not predictions:
            return None
        return max(predictions, key=lambda pred: (pred.conformal_lower, pred.expected_return))
