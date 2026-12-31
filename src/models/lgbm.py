from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

from src.features.engineering import FraudFeaturePreprocessor
from src.models.calibration import ProbabilityCalibrator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 1500,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def temporal_calibration_split(
    train_df: pd.DataFrame,
    cal_ratio: float = 0.15,
    time_col: str = "TransactionDT",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split Train into (train_fit, train_cal), keeping tied timestamps together."""
    if not (0.0 < cal_ratio < 0.5):
        raise ValueError(f"cal_ratio must be in (0, 0.5), got {cal_ratio}")

    ordered = train_df.sort_values(time_col, kind="mergesort")
    cutoff = ordered[time_col].quantile(1.0 - cal_ratio)

    fit_df = ordered.loc[ordered[time_col] <= cutoff].copy()
    cal_df = ordered.loc[ordered[time_col] > cutoff].copy()

    if fit_df.empty or cal_df.empty:
        raise ValueError(
            "Unable to create non-empty chronological fit/calibration split (timestamps may be constant)."
        )
    return fit_df, cal_df


def train_lgbm_baseline(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray | pd.Series,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray | pd.Series,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 50,
) -> lgb.LGBMClassifier:
    """Train a LightGBM binary classifier with early stopping on the calibration holdout."""
    cfg = dict(DEFAULT_LGBM_PARAMS)
    if params:
        cfg.update(params)

    model = lgb.LGBMClassifier(**cfg)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_cal, y_cal)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
    )
    return model


def plot_feature_importance(
    model: lgb.LGBMClassifier,
    feature_names: list[str],
    output_path: str | Path,
    top_n: int = 20,
) -> Path:
    """Save a horizontal bar chart of the top-N features ranked by total gain."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gains = model.booster_.feature_importance(importance_type="gain")
    imp = (
        pd.Series(gains, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values)
    ax.set_xlabel("Total Split Gain")
    ax.set_title(f"LightGBM Baseline - Top {top_n} Features (Gain)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


@dataclass
class FraudModelBundle:
    """Self-contained inference artifact combining preprocessor, LightGBM, and calibrator."""

    preprocessor: FraudFeaturePreprocessor
    model: lgb.LGBMClassifier
    calibrator: ProbabilityCalibrator
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_raw_proba(self, engineered_df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(engineered_df)
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)

    def predict_proba(self, engineered_df: pd.DataFrame) -> np.ndarray:
        raw_p = self.predict_raw_proba(engineered_df)
        return self.calibrator.transform(raw_p)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @classmethod
    def load(cls, path: str | Path) -> FraudModelBundle:
        bundle = joblib.load(Path(path))
        if not isinstance(bundle, cls):
            raise TypeError(f"Expected FraudModelBundle, got {type(bundle).__name__}")
        return bundle