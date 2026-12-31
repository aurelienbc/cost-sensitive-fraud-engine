from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CalibrationMethod = Literal["none", "sigmoid", "isotonic"]


def _safe_logit(proba: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities into clipped log-odds for Platt scaling."""
    p = np.clip(np.asarray(proba, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class ProbabilityCalibrator:
    """Post-hoc 1D probability calibrator fitted strictly on a held-out calibration split."""

    def __init__(self, method: CalibrationMethod = "sigmoid") -> None:
        if method not in ("none", "sigmoid", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method = method
        self._estimator: LogisticRegression | IsotonicRegression | None = None
        self.is_fitted_: bool = False

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        p = np.asarray(raw_proba, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int32)

        if self.method == "sigmoid":
            logits = _safe_logit(p).reshape(-1, 1)
            lr = LogisticRegression(solver="lbfgs")
            lr.fit(logits, y)
            self._estimator = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._estimator = iso

        self.is_fitted_ = True
        return self

    def transform(self, raw_proba: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("ProbabilityCalibrator must be fitted before calling transform().")

        p = np.clip(np.asarray(raw_proba, dtype=np.float64), 0.0, 1.0)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            assert isinstance(self._estimator, LogisticRegression)
            logits = _safe_logit(p).reshape(-1, 1)
            return self._estimator.predict_proba(logits)[:, 1]

        assert isinstance(self._estimator, IsotonicRegression)
        return np.clip(self._estimator.predict(p), 0.0, 1.0)


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Weighted average gap between predicted confidence and empirical fraud rate."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_proba, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, bin_edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0

    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute ranking (PR-AUC, ROC-AUC) and calibration (Brier, LogLoss, ECE) metrics."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_proba, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins=10),
        "base_rate": float(np.mean(y)),
    }


def plot_reliability_diagram(
    y_true: np.ndarray,
    proba_by_name: dict[str, np.ndarray],
    output_path: str | Path,
    n_bins: int = 10,
) -> Path:
    """Save a calibration reliability diagram comparing raw vs calibrated probabilities."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")

    for name, proba in proba_by_name.items():
        prob_true, prob_pred = calibration_curve(
            y_true, proba, n_bins=n_bins, strategy="quantile"
        )
        brier = brier_score_loss(y_true, proba)
        ece = expected_calibration_error(y_true, proba, n_bins=n_bins)
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            linewidth=1.8,
            label=f"{name} (Brier={brier:.4f}, ECE={ece:.4f})",
        )

    ax.set_xlabel("Mean predicted fraud probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Reliability Diagram (Validation Set - Quantile Bins)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out