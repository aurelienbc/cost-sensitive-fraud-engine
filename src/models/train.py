from __future__ import annotations

import subprocess
import time
from pathlib import Path

import mlflow
import pandas as pd

from src.config import load_config
from src.data.loader import load_ieee_cis
from src.data.splitter import temporal_train_val_test_split
from src.features import (
    FraudFeaturePreprocessor,
    add_causal_velocity_features,
    add_stateless_features,
)
from src.models.calibration import (
    CalibrationMethod,
    ProbabilityCalibrator,
    compute_binary_metrics,
    plot_reliability_diagram,
)
from src.models.lgbm import (
    DEFAULT_LGBM_PARAMS,
    FraudModelBundle,
    plot_feature_importance,
    temporal_calibration_split,
    train_lgbm_baseline,
)


def _get_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def run_training(
    data_dir: str = "data/raw",
    artifacts_dir: str = "artifacts",
    experiment_name: str = "cost-sensitive-fraud-engine",
    run_name: str = "lgbm_baseline_v1",
    cal_ratio: float = 0.15,
    early_stopping_rounds: int = 50,
    tracking_uri: str = "sqlite:///mlflow.db",
) -> FraudModelBundle:
    t0 = time.time()
    cfg = load_config()
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading IEEE-CIS data & engineering stateless + causal features...")
    df = load_ieee_cis(data_dir)
    df = add_stateless_features(df)
    df = add_causal_velocity_features(df)

    print("[2/5] Applying strict temporal Train / Val / Test split (Test stays locked)...")
    splits = temporal_train_val_test_split(df, cfg.split)
    fit_df, cal_df = temporal_calibration_split(splits.train, cal_ratio=cal_ratio)

    prep = FraudFeaturePreprocessor()
    X_fit = prep.fit_transform(fit_df)
    y_fit = fit_df["isFraud"].to_numpy()

    X_cal = prep.transform(cal_df)
    y_cal = cal_df["isFraud"].to_numpy()

    X_val = prep.transform(splits.val)
    y_val = splits.val["isFraud"].to_numpy()

    print(
        f"      Shapes -> train_fit={X_fit.shape} | train_cal={X_cal.shape} | val={X_val.shape} "
        f"| test(locked)={splits.test.shape}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            {
                "git_sha": _get_git_sha(),
                "model_family": "lightgbm",
                "stage": "baseline_v1",
            }
        )
        mlflow.log_params(
            {
                **DEFAULT_LGBM_PARAMS,
                "cal_ratio": cal_ratio,
                "early_stopping_rounds": early_stopping_rounds,
                "n_features": len(prep.feature_names_),
                "n_categoricals": len(prep.cat_categories_),
                "n_train_fit": len(X_fit),
                "n_train_cal": len(X_cal),
                "n_val": len(X_val),
            }
        )

        print("[3/5] Training LightGBM baseline with early stopping on train_cal...")
        model = train_lgbm_baseline(
            X_fit=X_fit,
            y_fit=y_fit,
            X_cal=X_cal,
            y_cal=y_cal,
            early_stopping_rounds=early_stopping_rounds,
        )
        best_iter = int(model.best_iteration_ or DEFAULT_LGBM_PARAMS["n_estimators"])
        mlflow.log_metric("best_iteration", best_iter)
        print(f"      Best iteration: {best_iter}")

        print("[4/5] Fitting calibrators on train_cal & evaluating on untouched Val...")
        cal_raw_proba = model.predict_proba(X_cal)[:, 1]
        val_raw_proba = model.predict_proba(X_val)[:, 1]

        calibrators: dict[CalibrationMethod, ProbabilityCalibrator] = {}
        val_probas: dict[str, any] = {}
        metrics_table: list[dict[str, float | str]] = []

        for method in ("none", "sigmoid", "isotonic"):
            calibrator = ProbabilityCalibrator(method=method).fit(cal_raw_proba, y_cal)
            calibrators[method] = calibrator
            val_p = calibrator.transform(val_raw_proba)
            val_probas[method] = val_p

            m = compute_binary_metrics(y_val, val_p)
            metrics_table.append({"method": method, **m})
            for k, v in m.items():
                mlflow.log_metric(f"val_{method}_{k}", v)

        summary_df = pd.DataFrame(metrics_table).set_index("method")
        best_method: CalibrationMethod = summary_df["log_loss"].idxmin()  # type: ignore[assignment]
        best_calibrator = calibrators[best_method]

        mlflow.log_param("selected_calibrator", best_method)
        for k, v in summary_df.loc[best_method].items():
            mlflow.log_metric(f"val_selected_{k}", float(v))

        print("\n=== Validation Metrics (Raw vs Calibrated) ===")
        print(summary_df[["pr_auc", "roc_auc", "brier_score", "log_loss", "ece"]].round(5))
        print(f"Selected calibrator (lowest val LogLoss): {best_method}\n")

        print("[5/5] Saving plots, model bundle, and logging MLflow artifacts...")
        rel_plot = plot_reliability_diagram(
            y_true=y_val,
            proba_by_name=val_probas,
            output_path=out_dir / "reliability_diagram_val.png",
        )
        imp_plot = plot_feature_importance(
            model=model,
            feature_names=prep.feature_names_,
            output_path=out_dir / "feature_importance_top20.png",
        )

        bundle = FraudModelBundle(
            preprocessor=prep,
            model=model,
            calibrator=best_calibrator,
            metadata={
                "run_name": run_name,
                "git_sha": _get_git_sha(),
                "best_iteration": best_iter,
                "selected_calibrator": best_method,
                "val_metrics": summary_df.loc[best_method].to_dict(),
            },
        )
        bundle_path = bundle.save(out_dir / "lgbm_baseline_v1.joblib")

        mlflow.log_artifact(str(rel_plot), artifact_path="plots")
        mlflow.log_artifact(str(imp_plot), artifact_path="plots")
        mlflow.log_artifact(str(bundle_path), artifact_path="model_bundle")

        elapsed = time.time() - t0
        mlflow.log_metric("training_seconds", elapsed)
        print(f"Done in {elapsed:.1f}s | Bundle saved to: {bundle_path}")
        print(f"View MLflow UI with: mlflow ui --backend-store-uri {tracking_uri}")

    return bundle


if __name__ == "__main__":
    run_training()