from __future__ import annotations

from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.loader import load_ieee_cis
from src.data.splitter import temporal_train_val_test_split
from src.decision.policy import (
    ACTION_APPROVE,
    ACTION_BLOCK,
    CostSensitiveDecisionPolicy,
    evaluate_policy,
    optimize_fixed_binary_threshold,
)
from src.features import add_causal_velocity_features, add_stateless_features
from src.models import FraudModelBundle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_cost_breakdown(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Stacked bar chart comparing Fraud Loss, False Block Cost, and Review Cost per policy."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    policies = summary_df.index.tolist()
    fraud_loss = summary_df["fraud_loss_usd"].to_numpy()
    fp_cost = summary_df["fp_cost_usd"].to_numpy()
    rev_cost = summary_df["review_cost_usd"].to_numpy()

    x = np.arange(len(policies))
    ax.bar(x, fraud_loss, label="Fraud Loss (FN)")
    ax.bar(x, fp_cost, bottom=fraud_loss, label="False Block Cost (FP)")
    ax.bar(x, rev_cost, bottom=fraud_loss + fp_cost, label="Manual Review Cost")

    for i, total in enumerate(summary_df["total_cost_usd"].to_numpy()):
        ax.text(i, total * 1.015, f"${total:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=15, ha="right")
    ax.set_ylabel("Total Validation Cost (USD)")
    ax.set_title("Cost-Sensitive Decision Engine — Policy Comparison (Validation Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_decision_evaluation(
    data_dir: str = "data/raw",
    bundle_path: str = "artifacts/lgbm_baseline_v1.joblib",
    artifacts_dir: str = "artifacts",
    max_review_rate: float = 0.02,
    experiment_name: str = "cost-sensitive-fraud-engine",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> pd.DataFrame:
    cfg = load_config()
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading model bundle & engineering features on Val (Test stays locked)...")
    bundle = FraudModelBundle.load(bundle_path)
    df = load_ieee_cis(data_dir)
    df = add_stateless_features(df)
    df = add_causal_velocity_features(df)
    splits = temporal_train_val_test_split(df, cfg.split)

    val_df = splits.val
    y_val = val_df[cfg.split.target_col].to_numpy(dtype=np.int32)
    amt_val = val_df[cfg.split.amount_col].to_numpy(dtype=np.float64)
    proba_val = bundle.predict_proba(val_df)

    print(
        f"      Calibrator in bundle: {bundle.calibrator.method} | "
        f"Val rows={len(val_df):,} | Frauds={int(y_val.sum()):,} (${amt_val[y_val == 1].sum():,.0f})"
    )

    print("[2/4] Evaluating baselines & Bayes cost-sensitive policies on Val...")
    rows: list[dict[str, float | str]] = []

    # 1. Baseline: Approve All
    approve_all_actions = np.full(len(y_val), ACTION_APPROVE, dtype=object)
    m_all = evaluate_policy(y_val, amt_val, approve_all_actions, cfg.costs)
    rows.append({"policy": "1_approve_all", **m_all})

    # 2. Baseline: Default ML threshold (0.50)
    default_actions = np.where(proba_val >= 0.50, ACTION_BLOCK, ACTION_APPROVE)
    m_def = evaluate_policy(y_val, amt_val, default_actions, cfg.costs)
    rows.append({"policy": "2_fixed_t_0.50", **m_def})

    # 3. Baseline: Optimized single static binary threshold (no amount awareness, no review)
    best_t, m_bin = optimize_fixed_binary_threshold(y_val, proba_val, amt_val, cfg.costs)
    rows.append({"policy": f"3_static_binary_t={best_t:.2f}", **m_bin})

    # 4. V1 Unconstrained Bayes Expected-Cost Policy (dynamic thresholds by amount)
    bayes_free = CostSensitiveDecisionPolicy(costs=cfg.costs)
    actions_free = bayes_free.decide(proba_val, amt_val)
    m_free = evaluate_policy(y_val, amt_val, actions_free, cfg.costs)
    rows.append({"policy": "4_bayes_unconstrained", **m_free})

    # 5. V1+ Capacity-Constrained Bayes Policy (Lagrangian shadow price lambda*)
    bayes_cap = CostSensitiveDecisionPolicy(costs=cfg.costs).fit_capacity_constraint(
        val_proba=proba_val,
        val_amounts=amt_val,
        max_review_rate=max_review_rate,
    )
    actions_cap = bayes_cap.decide(proba_val, amt_val)
    m_cap = evaluate_policy(y_val, amt_val, actions_cap, cfg.costs)
    rows.append({"policy": f"5_bayes_cap_{int(max_review_rate * 100)}pct", **m_cap})

    summary_df = pd.DataFrame(rows).set_index("policy")
    baseline_cost = m_all["total_cost_usd"]
    summary_df["savings_vs_approve_all_pct"] = (
        100.0 * (baseline_cost - summary_df["total_cost_usd"]) / baseline_cost
    )

    print("\n=== Validation Policy Comparison (USD & Operational Rates) ===")
    display_cols = [
        "total_cost_usd",
        "savings_vs_approve_all_pct",
        "fraud_loss_usd",
        "fp_cost_usd",
        "review_cost_usd",
        "review_rate",
        "block_rate",
        "fraud_dollar_capture_rate",
    ]
    print(summary_df[display_cols].round(4).to_string())
    print(
        f"\nLagrangian shadow price (max_review_rate={max_review_rate:.1%}): "
        f"lambda* = ${bayes_cap.review_shadow_price:.4f}\n"
    )

    print("[3/4] Saving decision policy artifact & cost chart...")
    policy_path = bayes_cap.save(out_dir / "decision_policy_v1.joblib")
    chart_path = plot_cost_breakdown(summary_df, out_dir / "decision_cost_comparison_val.png")
    csv_path = out_dir / "decision_policy_comparison_val.csv"
    summary_df.to_csv(csv_path)

    print("[4/4] Logging decision evaluation to MLflow...")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="decision_engine_v1_val"):
        mlflow.log_params(
            {
                "bundle_path": bundle_path,
                "calibrator": bundle.calibrator.method,
                "fn_fixed_cost": cfg.costs.fn_fixed_cost,
                "fn_amount_multiplier": cfg.costs.fn_amount_multiplier,
                "fp_block_cost": cfg.costs.fp_block_cost,
                "manual_review_cost": cfg.costs.manual_review_cost,
                "review_catch_rate": cfg.costs.review_catch_rate,
                "max_review_rate": max_review_rate,
                "static_binary_best_t": best_t,
            }
        )
        mlflow.log_metric("lagrangian_shadow_price_usd", bayes_cap.review_shadow_price)
        for policy_name, row in summary_df.iterrows():
            prefix = str(policy_name).split("=")[0]
            mlflow.log_metric(f"{prefix}_total_cost_usd", float(row["total_cost_usd"]))
            mlflow.log_metric(f"{prefix}_savings_pct", float(row["savings_vs_approve_all_pct"]))
            mlflow.log_metric(f"{prefix}_review_rate", float(row["review_rate"]))
            mlflow.log_metric(f"{prefix}_block_rate", float(row["block_rate"]))
            mlflow.log_metric(
                f"{prefix}_fraud_dollar_capture", float(row["fraud_dollar_capture_rate"])
            )

        mlflow.log_artifact(str(chart_path), artifact_path="plots")
        mlflow.log_artifact(str(csv_path), artifact_path="tables")
        mlflow.log_artifact(str(policy_path), artifact_path="decision_policy")

    print(f"Done | Policy saved to: {policy_path}")
    return summary_df


if __name__ == "__main__":
    run_decision_evaluation()