from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import CostConfig

ACTION_APPROVE = "APPROVE"
ACTION_REVIEW = "REVIEW"
ACTION_BLOCK = "BLOCK"
ACTION_LABELS = np.array([ACTION_APPROVE, ACTION_REVIEW, ACTION_BLOCK], dtype=object)


def fn_cost_vector(amounts: np.ndarray, costs: CostConfig) -> np.ndarray:
    """Dollar loss of an undetected fraud (fixed chargeback fee + amount multiplier)."""
    amt = np.maximum(np.asarray(amounts, dtype=np.float64), 0.0)
    return costs.fn_fixed_cost + costs.fn_amount_multiplier * amt


def expected_action_costs(
    proba: np.ndarray,
    amounts: np.ndarray,
    costs: CostConfig,
    review_shadow_price: float = 0.0,
) -> np.ndarray:
    """Return an (N, 3) matrix of expected costs for [APPROVE, REVIEW, BLOCK]."""
    if review_shadow_price < 0.0:
        raise ValueError(f"review_shadow_price must be >= 0, got {review_shadow_price}")

    p = np.clip(np.asarray(proba, dtype=np.float64), 0.0, 1.0)
    c_fn = fn_cost_vector(amounts, costs)
    eff_review_cost = costs.manual_review_cost + review_shadow_price

    cost_approve = p * c_fn
    cost_review = eff_review_cost + p * (1.0 - costs.review_catch_rate) * c_fn
    cost_block = (1.0 - p) * costs.fp_block_cost

    return np.column_stack([cost_approve, cost_review, cost_block])


def compute_dynamic_thresholds(
    amounts: np.ndarray,
    costs: CostConfig,
    review_shadow_price: float = 0.0,
) -> dict[str, np.ndarray]:
    """Closed-form Bayes-optimal probability thresholds as a function of transaction amount."""
    c_fn = fn_cost_vector(amounts, costs)
    c_fp = costs.fp_block_cost
    eff_rev = costs.manual_review_cost + review_shadow_price
    r = costs.review_catch_rate

    t_review = np.clip(eff_rev / np.maximum(r * c_fn, 1e-12), 0.0, 1.0)
    t_block = np.clip((c_fp - eff_rev) / np.maximum(c_fp + (1.0 - r) * c_fn, 1e-12), 0.0, 1.0)
    t_binary = np.clip(c_fp / np.maximum(c_fp + c_fn, 1e-12), 0.0, 1.0)

    return {
        "t1_review": t_review,
        "t2_block": t_block,
        "t_binary": t_binary,
    }


@dataclass
class CostSensitiveDecisionPolicy:
    """Bayes-optimal 3-tier fraud decision engine (APPROVE / REVIEW / BLOCK).

    Optionally enforces an operational manual-review capacity cap via a Lagrangian
    shadow price fitted strictly on the validation set.
    """

    costs: CostConfig
    review_shadow_price: float = 0.0
    max_review_rate: float | None = None

    def decide(self, proba: np.ndarray, amounts: np.ndarray) -> np.ndarray:
        """Choose the minimum expected-cost action for each transaction."""
        cost_matrix = expected_action_costs(
            proba=proba,
            amounts=amounts,
            costs=self.costs,
            review_shadow_price=self.review_shadow_price,
        )
        best_idx = np.argmin(cost_matrix, axis=1)
        return ACTION_LABELS[best_idx]

    def decide_single(self, proba: float, amount: float) -> dict[str, Any]:
        """Single-transaction decision payload formatted for FastAPI serving."""
        p_arr = np.array([proba], dtype=np.float64)
        a_arr = np.array([amount], dtype=np.float64)

        raw_costs = expected_action_costs(p_arr, a_arr, self.costs, review_shadow_price=0.0)[0]
        eff_costs = expected_action_costs(
            p_arr, a_arr, self.costs, review_shadow_price=self.review_shadow_price
        )[0]
        best_idx = int(np.argmin(eff_costs))
        action = str(ACTION_LABELS[best_idx])
        thresholds = compute_dynamic_thresholds(
            a_arr, self.costs, review_shadow_price=self.review_shadow_price
        )

        return {
            "action": action,
            "fraud_probability": float(p_arr[0]),
            "transaction_amount": float(a_arr[0]),
            "expected_costs_usd": {
                ACTION_APPROVE: round(float(raw_costs[0]), 4),
                ACTION_REVIEW: round(float(raw_costs[1]), 4),
                ACTION_BLOCK: round(float(raw_costs[2]), 4),
            },
            "expected_savings_vs_approve_usd": round(float(raw_costs[0] - raw_costs[best_idx]), 4),
            "dynamic_thresholds": {
                "t1_review": round(float(thresholds["t1_review"][0]), 5),
                "t2_block": round(float(thresholds["t2_block"][0]), 5),
                "t_binary": round(float(thresholds["t_binary"][0]), 5),
            },
            "review_shadow_price": round(float(self.review_shadow_price), 4),
        }

    def fit_capacity_constraint(
        self,
        val_proba: np.ndarray,
        val_amounts: np.ndarray,
        max_review_rate: float,
        n_iter: int = 60,
    ) -> CostSensitiveDecisionPolicy:
        """Find the smallest Lagrangian shadow price lambda >= 0 keeping review_rate <= max_review_rate."""
        if not (0.0 <= max_review_rate <= 1.0):
            raise ValueError(f"max_review_rate must be in [0, 1], got {max_review_rate}")

        self.max_review_rate = max_review_rate

        def _review_rate(lam: float) -> float:
            cm = expected_action_costs(val_proba, val_amounts, self.costs, review_shadow_price=lam)
            return float(np.mean(np.argmin(cm, axis=1) == 1))

        # Already feasible at zero shadow price
        if _review_rate(0.0) <= max_review_rate:
            self.review_shadow_price = 0.0
            return self

        # Analytical upper bound: once C_rev + lambda >= C_fp, REVIEW is strictly dominated everywhere
        low = 0.0
        high = max(0.0, self.costs.fp_block_cost - self.costs.manual_review_cost) + 1e-6

        for _ in range(n_iter):
            mid = 0.5 * (low + high)
            if _review_rate(mid) > max_review_rate:
                low = mid
            else:
                high = mid

        self.review_shadow_price = float(high)
        return self

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> CostSensitiveDecisionPolicy:
        policy = joblib.load(Path(path))
        if not isinstance(policy, cls):
            raise TypeError(f"Expected CostSensitiveDecisionPolicy, got {type(policy).__name__}")
        return policy


def evaluate_policy(
    y_true: np.ndarray,
    amounts: np.ndarray,
    actions: np.ndarray,
    costs: CostConfig,
) -> dict[str, float]:
    """Compute exact business KPIs and realized dollar costs for a set of decisions."""
    y = np.asarray(y_true, dtype=np.int32)
    amt = np.maximum(np.asarray(amounts, dtype=np.float64), 0.0)
    act = np.asarray(actions, dtype=object)
    c_fn = fn_cost_vector(amt, costs)

    is_approve = act == ACTION_APPROVE
    is_review = act == ACTION_REVIEW
    is_block = act == ACTION_BLOCK
    is_fraud = y == 1
    is_legit = y == 0

    fraud_loss_approve = float(np.sum(c_fn[is_approve & is_fraud]))
    fraud_loss_review_residual = float(
        np.sum((1.0 - costs.review_catch_rate) * c_fn[is_review & is_fraud])
    )
    fraud_loss_total = fraud_loss_approve + fraud_loss_review_residual

    fp_cost_total = float(np.sum(is_block & is_legit) * costs.fp_block_cost)
    review_cost_total = float(np.sum(is_review) * costs.manual_review_cost)
    total_cost = fraud_loss_total + fp_cost_total + review_cost_total

    # Dollar & count capture rates (accounting for analyst catch rate on reviewed frauds)
    total_fraud_dollars = float(np.sum(amt[is_fraud]))
    caught_fraud_dollars = float(
        np.sum(amt[is_block & is_fraud])
        + costs.review_catch_rate * np.sum(amt[is_review & is_fraud])
    )

    total_frauds = int(np.sum(is_fraud))
    caught_frauds = float(
        np.sum(is_block & is_fraud) + costs.review_catch_rate * np.sum(is_review & is_fraud)
    )

    n = len(y)
    n_legit = int(np.sum(is_legit))

    return {
        "total_cost_usd": total_cost,
        "cost_per_tx_usd": total_cost / n if n > 0 else 0.0,
        "fraud_loss_usd": fraud_loss_total,
        "fp_cost_usd": fp_cost_total,
        "review_cost_usd": review_cost_total,
        "approve_rate": float(np.mean(is_approve)) if n > 0 else 0.0,
        "review_rate": float(np.mean(is_review)) if n > 0 else 0.0,
        "block_rate": float(np.mean(is_block)) if n > 0 else 0.0,
        "fraud_dollar_capture_rate": (
            caught_fraud_dollars / total_fraud_dollars if total_fraud_dollars > 0 else 0.0
        ),
        "fraud_count_capture_rate": caught_frauds / total_frauds if total_frauds > 0 else 0.0,
        "false_block_rate": float(np.sum(is_block & is_legit) / n_legit) if n_legit > 0 else 0.0,
    }


def optimize_fixed_binary_threshold(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    amounts_val: np.ndarray,
    costs: CostConfig,
    grid_size: int = 201,
) -> tuple[float, dict[str, float]]:
    """Baseline: single static threshold t* (BLOCK if p >= t* else APPROVE) minimizing Val cost."""
    best_t = 0.5
    best_metrics: dict[str, float] | None = None

    for t in np.linspace(0.0, 1.0, grid_size):
        actions = np.where(proba_val >= t, ACTION_BLOCK, ACTION_APPROVE)
        metrics = evaluate_policy(y_val, amounts_val, actions, costs)
        if best_metrics is None or metrics["total_cost_usd"] < best_metrics["total_cost_usd"]:
            best_t = float(t)
            best_metrics = metrics

    assert best_metrics is not None
    return best_t, best_metrics