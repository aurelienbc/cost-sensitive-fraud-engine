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
from src.models import FraudModelBundle, compute_binary_metrics, plot_reliability_diagram
from src.monitoring import compute_drift_report, plot_drift_summary

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _plot_test_cost_breakdown(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Stacked bar chart for Test policies with headroom so bar labels never overlap the title."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    policies = summary_df.index.tolist()
    fraud_loss = summary_df["fraud_loss_usd"].to_numpy()
    fp_cost = summary_df["fp_cost_usd"].to_numpy()
    rev_cost = summary_df["review_cost_usd"].to_numpy()
    totals = summary_df["total_cost_usd"].to_numpy()

    x = np.arange(len(policies))
    ax.bar(x, fraud_loss, label="Fraud Loss (FN)")
    ax.bar(x, fp_cost, bottom=fraud_loss, label="False Block Cost (FP)")
    ax.bar(x, rev_cost, bottom=fraud_loss + fp_cost, label="Manual Review Cost")

    for i, total in enumerate(totals):
        ax.text(i, total * 1.015, f"${total:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylim(0.0, float(np.max(totals)) * 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=15, ha="right")
    ax.set_ylabel("Total Test Cost (USD)")
    ax.set_title("Final Locked Test Evaluation — Cost-Sensitive Policy Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_final_test_evaluation(
    data_dir: str = "data/raw",
    bundle_path: str = "artifacts/lgbm_baseline_v1.joblib",
    policy_path: str = "artifacts/decision_policy_v1.joblib",
    artifacts_dir: str = "artifacts",
    experiment_name: str = "cost-sensitive-fraud-engine",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One-shot final evaluation on the locked chronological Test split (zero refitting)."""
    cfg = load_config()
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading frozen model bundle & frozen decision policy (zero refitting)...")
    bundle = FraudModelBundle.load(bundle_path)
    frozen_policy = CostSensitiveDecisionPolicy.load(policy_path)

    df = load_ieee_cis(data_dir)
    df = add_stateless_features(df)
    df = add_causal_velocity_features(df)
    splits = temporal_train_val_test_split(df, cfg.split)

    val_df = splits.val
    test_df = splits.test

    y_val = val_df[cfg.split.target_col].to_numpy(dtype=np.int32)
    amt_val = val_df[cfg.split.amount_col].to_numpy(dtype=np.float64)
    proba_val = bundle.predict_proba(val_df)

    y_test = test_df[cfg.split.target_col].to_numpy(dtype=np.int32)
    amt_test = test_df[cfg.split.amount_col].to_numpy(dtype=np.float64)
    raw_proba_test = bundle.predict_raw_proba(test_df)
    proba_test = bundle.predict_proba(test_df)

    print(
        f"      Frozen calibrator: {bundle.calibrator.method} | "
        f"Frozen lambda*: ${frozen_policy.review_shadow_price:.4f}\n"
        f"      Test rows={len(test_df):,} | Frauds={int(y_test.sum()):,} "
        f"(${amt_test[y_test == 1].sum():,.0f})"
    )

    print("[2/5] Comparing ML ranking & calibration metrics (Val vs Test)...")
    ml_df = pd.DataFrame(
        [
            {"split": "val_calibrated", **compute_binary_metrics(y_val, proba_val)},
            {"split": "test_raw", **compute_binary_metrics(y_test, raw_proba_test)},
            {"split": "test_calibrated", **compute_binary_metrics(y_test, proba_test)},
        ]
    ).set_index("split")
    print("\n=== ML Metrics: Validation vs Locked Test ===")
    print(ml_df[["pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "base_rate"]].round(5))

    print("\n[3/5] Evaluating frozen decision policies out-of-sample on Test...")
    # Static binary baseline threshold is fitted STRICTLY on Val, then frozen for Test
    frozen_static_t, _ = optimize_fixed_binary_threshold(y_val, proba_val, amt_val, cfg.costs)

    rows: list[dict[str, float | str]] = []
    m_all = evaluate_policy(y_test, amt_test, np.full(len(y_test), ACTION_APPROVE, dtype=object), cfg.costs)
    rows.append({"policy": "1_approve_all", **m_all})

    m_def = evaluate_policy(
        y_test, amt_test, np.where(proba_test >= 0.50, ACTION_BLOCK, ACTION_APPROVE), cfg.costs
    )
    rows.append({"policy": "2_fixed_t_0.50", **m_def})

    m_bin = evaluate_policy(
        y_test, amt_test, np.where(proba_test >= frozen_static_t, ACTION_BLOCK, ACTION_APPROVE), cfg.costs
    )
    rows.append({"policy": f"3_static_binary_t={frozen_static_t:.2f}", **m_bin})

    bayes_free = CostSensitiveDecisionPolicy(costs=cfg.costs)
    m_free = evaluate_policy(y_test, amt_test, bayes_free.decide(proba_test, amt_test), cfg.costs)
    rows.append({"policy": "4_bayes_unconstrained", **m_free})

    m_cap = evaluate_policy(y_test, amt_test, frozen_policy.decide(proba_test, amt_test), cfg.costs)
    cap_pct = int(round((frozen_policy.max_review_rate or 0.02) * 100))
    rows.append({"policy": f"5_bayes_cap_{cap_pct}pct_frozen_lambda", **m_cap})

    policy_df = pd.DataFrame(rows).set_index("policy")
    baseline_cost = m_all["total_cost_usd"]
    policy_df["savings_vs_approve_all_pct"] = (
        100.0 * (baseline_cost - policy_df["total_cost_usd"]) / baseline_cost
    )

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
    print("\n=== Locked Test Policy Comparison (Out-of-Sample USD & Rates) ===")
    print(policy_df[display_cols].round(4).to_string())

    print("\n[4/5] Computing feature & score drift report (Val -> Test)...")
    gains = bundle.model.booster_.feature_importance(importance_type="gain")
    top_model_features = (
        pd.Series(gains, index=bundle.preprocessor.feature_names_)
        .sort_values(ascending=False)
        .head(15)
        .index.tolist()
    )
    domain_watchlist = [
        "TransactionAmt",
        "card_uid_tx_count_1h",
        "card_uid_tx_count_24h",
        "card_uid_time_since_last_tx",
    ]
    X_val = bundle.preprocessor.transform(val_df)
    X_test = bundle.preprocessor.transform(test_df)
    monitored_features = list(dict.fromkeys(top_model_features + domain_watchlist))

    drift_df = compute_drift_report(
        ref_df=X_val,
        cur_df=X_test,
        features=monitored_features,
        ref_scores=proba_val,
        cur_scores=proba_test,
    )
    print("\n=== Drift Report (Val -> Test, Top 12 by PSI) ===")
    print(
        drift_df[["feature", "kind", "psi", "ks_stat", "missing_rate_delta", "status"]]
        .head(12)
        .round(4)
        .to_string(index=False)
    )

    print("\n[5/5] Saving Test plots, tables & logging final verdict to MLflow...")
    cost_chart = _plot_test_cost_breakdown(policy_df, out_dir / "decision_cost_comparison_test.png")
    drift_chart = plot_drift_summary(
        drift_df=drift_df,
        ref_scores=proba_val,
        cur_scores=proba_test,
        output_path=out_dir / "drift_summary_val_to_test.png",
        ref_label="Validation",
        cur_label="Test",
    )
    rel_chart = plot_reliability_diagram(
        y_true=y_test,
        proba_by_name={"raw": raw_proba_test, bundle.calibrator.method: proba_test},
        output_path=out_dir / "reliability_diagram_test.png",
    )

    ml_csv = out_dir / "ml_metrics_val_vs_test.csv"
    policy_csv = out_dir / "decision_policy_comparison_test.csv"
    drift_csv = out_dir / "drift_report_val_to_test.csv"
    ml_df.to_csv(ml_csv)
    policy_df.to_csv(policy_csv)
    drift_df.to_csv(drift_csv, index=False)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="final_test_evaluation_v1"):
        mlflow.log_params(
            {
                "bundle_path": bundle_path,
                "policy_path": policy_path,
                "frozen_static_binary_t": frozen_static_t,
                "frozen_lambda_usd": frozen_policy.review_shadow_price,
                "max_review_rate_target": frozen_policy.max_review_rate,
            }
        )
        for k, v in ml_df.loc["test_calibrated"].items():
            mlflow.log_metric(f"test_calibrated_{k}", float(v))

        cap_row = policy_df.iloc[-1]
        mlflow.log_metric("test_bayes_cap_total_cost_usd", float(cap_row["total_cost_usd"]))
        mlflow.log_metric("test_bayes_cap_savings_pct", float(cap_row["savings_vs_approve_all_pct"]))
        mlflow.log_metric("test_bayes_cap_review_rate", float(cap_row["review_rate"]))
        mlflow.log_metric("test_bayes_cap_block_rate", float(cap_row["block_rate"]))
        mlflow.log_metric(
            "test_bayes_cap_fraud_dollar_capture", float(cap_row["fraud_dollar_capture_rate"])
        )

        score_row = drift_df.loc[drift_df["feature"] == "__PREDICTED_SCORE__"].iloc[0]
        mlflow.log_metric("drift_score_psi", float(score_row["psi"]))
        mlflow.log_metric("drift_score_ks", float(score_row["ks_stat"]))
        mlflow.log_metric("drift_n_alerts", int((drift_df["status"] == "ALERT").sum()))
        mlflow.log_metric("drift_n_warnings", int((drift_df["status"] == "WARNING").sum()))

        for p in (cost_chart, drift_chart, rel_chart):
            mlflow.log_artifact(str(p), artifact_path="plots")
        for c in (ml_csv, policy_csv, drift_csv):
            mlflow.log_artifact(str(c), artifact_path="tables")

    print("Done | Final Test verdict and drift report logged to MLflow & artifacts/.")
    return ml_df, policy_df, drift_df


if __name__ == "__main__":
    run_final_test_evaluation()