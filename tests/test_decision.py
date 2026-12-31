from pathlib import Path

import numpy as np
import pytest

from src.config import CostConfig
from src.decision import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    ACTION_REVIEW,
    CostSensitiveDecisionPolicy,
    compute_dynamic_thresholds,
    evaluate_policy,
)


def _sample_costs() -> CostConfig:
    return CostConfig(
        fn_fixed_cost=20.0,
        fn_amount_multiplier=1.0,
        fp_block_cost=25.0,
        manual_review_cost=5.0,
        review_catch_rate=0.85,
    )


def test_dynamic_thresholds_are_amount_sensitive() -> None:
    costs = _sample_costs()
    policy = CostSensitiveDecisionPolicy(costs=costs)

    # Same fraud probability (8%), radically different transaction amounts
    small_tx = policy.decide_single(proba=0.08, amount=10.0)   # E[FN] = 0.08 * 30 = $2.40 < $5 review
    large_tx = policy.decide_single(proba=0.08, amount=500.0)  # E[FN] = 0.08 * 520 = $41.60 >> $5 review

    assert small_tx["action"] == ACTION_APPROVE
    assert large_tx["action"] in (ACTION_REVIEW, ACTION_BLOCK)
    assert large_tx["dynamic_thresholds"]["t1_review"] < small_tx["dynamic_thresholds"]["t1_review"]


def test_decide_matches_closed_form_thresholds() -> None:
    costs = _sample_costs()
    policy = CostSensitiveDecisionPolicy(costs=costs)

    amount = np.array([200.0, 200.0, 200.0])
    thr = compute_dynamic_thresholds(amount, costs)
    t1, t2 = thr["t1_review"][0], thr["t2_block"][0]
    assert 0.0 < t1 < t2 < 1.0

    probas = np.array([t1 * 0.5, 0.5 * (t1 + t2), min(0.99, t2 + 0.1)])
    actions = policy.decide(probas, amount)
    assert actions.tolist() == [ACTION_APPROVE, ACTION_REVIEW, ACTION_BLOCK]


def test_lagrangian_capacity_constraint_enforces_review_cap() -> None:
    costs = _sample_costs()
    rng = np.random.default_rng(42)
    probas = rng.beta(1.5, 10.0, size=5000)
    amounts = rng.lognormal(mean=4.5, sigma=0.8, size=5000)

    unconstrained = CostSensitiveDecisionPolicy(costs=costs)
    unconstrained_rate = float(np.mean(unconstrained.decide(probas, amounts) == ACTION_REVIEW))
    assert unconstrained_rate > 0.02

    constrained = CostSensitiveDecisionPolicy(costs=costs).fit_capacity_constraint(
        val_proba=probas,
        val_amounts=amounts,
        max_review_rate=0.02,
    )
    constrained_rate = float(np.mean(constrained.decide(probas, amounts) == ACTION_REVIEW))

    assert constrained.review_shadow_price > 0.0
    assert constrained_rate <= 0.02 + 1e-6


def test_evaluate_policy_exact_dollar_accounting() -> None:
    costs = _sample_costs()
    # Tx 0: Fraud $100 APPROVED  -> cost = 20 + 100 = 120
    # Tx 1: Legit $100 BLOCKED   -> cost = 25
    # Tx 2: Fraud $100 REVIEWED  -> cost = 5 (review) + 0.15 * 120 (missed) = 23
    # Tx 3: Legit $100 APPROVED  -> cost = 0
    y = np.array([1, 0, 1, 0])
    amt = np.array([100.0, 100.0, 100.0, 100.0])
    actions = np.array([ACTION_APPROVE, ACTION_BLOCK, ACTION_REVIEW, ACTION_APPROVE], dtype=object)

    m = evaluate_policy(y, amt, actions, costs)
    assert np.isclose(m["fraud_loss_usd"], 120.0 + 18.0)
    assert np.isclose(m["fp_cost_usd"], 25.0)
    assert np.isclose(m["review_cost_usd"], 5.0)
    assert np.isclose(m["total_cost_usd"], 168.0)
    assert np.isclose(m["false_block_rate"], 0.5)


def test_bayes_policy_beats_naive_baselines_and_roundtrips(tmp_path: Path) -> None:
    costs = _sample_costs()
    rng = np.random.default_rng(123)
    n = 10_000
    true_p = np.where(
        rng.random(n) < 0.08,
        rng.beta(4.0, 2.0, size=n),
        rng.beta(0.5, 20.0, size=n),
    )
    y = (rng.random(n) < true_p).astype(np.int32)
    amounts = rng.lognormal(mean=4.2, sigma=1.0, size=n)

    policy = CostSensitiveDecisionPolicy(costs=costs)
    bayes_cost = evaluate_policy(y, amounts, policy.decide(true_p, amounts), costs)["total_cost_usd"]
    all_approve_cost = evaluate_policy(
        y, amounts, np.full(n, ACTION_APPROVE, dtype=object), costs
    )["total_cost_usd"]
    fixed_05_cost = evaluate_policy(
        y, amounts, np.where(true_p >= 0.5, ACTION_BLOCK, ACTION_APPROVE), costs
    )["total_cost_usd"]

    assert bayes_cost < fixed_05_cost < all_approve_cost

    saved = policy.save(tmp_path / "policy.joblib")
    reloaded = CostSensitiveDecisionPolicy.load(saved)
    assert reloaded.costs == policy.costs
    assert reloaded.review_shadow_price == policy.review_shadow_price

    with pytest.raises(ValueError, match="max_review_rate"):
        policy.fit_capacity_constraint(true_p, amounts, max_review_rate=1.5)