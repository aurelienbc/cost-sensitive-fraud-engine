from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25


def classify_psi(psi_value: float) -> str:
    """Map a PSI value to standard risk-monitoring severity levels."""
    if psi_value >= PSI_ALERT_THRESHOLD:
        return "ALERT"
    if psi_value >= PSI_WARN_THRESHOLD:
        return "WARNING"
    return "OK"


def _psi_from_counts(
    ref_counts: np.ndarray,
    cur_counts: np.ndarray,
    eps: float = 1e-6,
) -> float:
    ref_total = float(np.sum(ref_counts))
    cur_total = float(np.sum(cur_counts))
    if ref_total == 0.0 or cur_total == 0.0:
        return 0.0

    p = np.maximum(ref_counts / ref_total, eps)
    q = np.maximum(cur_counts / cur_total, eps)
    p = p / np.sum(p)
    q = q / np.sum(q)
    return float(np.sum((q - p) * np.log(q / p)))


def numeric_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute PSI for a numeric variable using reference quantile bins + a dedicated NaN bin."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)

    ref_nan = int(np.sum(np.isnan(ref)))
    cur_nan = int(np.sum(np.isnan(cur)))
    ref_fin = ref[~np.isnan(ref)]
    cur_fin = cur[~np.isnan(cur)]

    if len(ref_fin) == 0 and len(cur_fin) == 0:
        return 0.0

    if len(ref_fin) > 0:
        edges = np.unique(np.quantile(ref_fin, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        edges = np.array([])

    if len(edges) >= 2:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_fin, bins=edges)
        cur_counts, _ = np.histogram(cur_fin, bins=edges)
    else:
        ref_counts = np.array([len(ref_fin)], dtype=np.float64)
        cur_counts = np.array([len(cur_fin)], dtype=np.float64)

    if ref_nan > 0 or cur_nan > 0:
        ref_counts = np.append(ref_counts.astype(np.float64), float(ref_nan))
        cur_counts = np.append(cur_counts.astype(np.float64), float(cur_nan))

    return _psi_from_counts(ref_counts, cur_counts, eps=eps)


def categorical_psi(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute PSI for a categorical feature, explicitly bucketing missing and unseen values."""
    ref_s = pd.Series(reference, dtype="object")
    cur_s = pd.Series(current, dtype="object")

    ref_clean = ref_s.where(~ref_s.isna(), "__MISSING__").astype(str)
    cur_clean = cur_s.where(~cur_s.isna(), "__MISSING__").astype(str)

    ref_vc = ref_clean.value_counts()
    ref_cats = set(ref_vc.index)
    cur_mapped = cur_clean.where(cur_clean.isin(ref_cats), "__UNSEEN__")
    cur_vc = cur_mapped.value_counts()

    all_cats = list(ref_vc.index)
    if "__UNSEEN__" in cur_vc.index and "__UNSEEN__" not in ref_cats:
        all_cats.append("__UNSEEN__")

    ref_counts = np.array([ref_vc.get(c, 0) for c in all_cats], dtype=np.float64)
    cur_counts = np.array([cur_vc.get(c, 0) for c in all_cats], dtype=np.float64)
    return _psi_from_counts(ref_counts, cur_counts, eps=eps)


def ks_drift(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value on non-missing numeric values."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref_fin = ref[~np.isnan(ref)]
    cur_fin = cur[~np.isnan(cur)]

    if len(ref_fin) == 0 or len(cur_fin) == 0:
        return 0.0, 1.0

    res = ks_2samp(ref_fin, cur_fin)
    return float(res.statistic), float(res.pvalue)


def compute_drift_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    features: Iterable[str],
    ref_scores: np.ndarray | None = None,
    cur_scores: np.ndarray | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build a feature + score drift monitoring table sorted by descending PSI."""
    rows: list[dict[str, float | str]] = []

    if ref_scores is not None and cur_scores is not None:
        s_psi = numeric_psi(ref_scores, cur_scores, n_bins=n_bins)
        s_ks, s_pval = ks_drift(ref_scores, cur_scores)
        rows.append(
            {
                "feature": "__PREDICTED_SCORE__",
                "kind": "score",
                "psi": s_psi,
                "ks_stat": s_ks,
                "ks_pvalue": s_pval,
                "missing_rate_ref": float(np.mean(np.isnan(ref_scores))),
                "missing_rate_cur": float(np.mean(np.isnan(cur_scores))),
                "missing_rate_delta": float(
                    np.mean(np.isnan(cur_scores)) - np.mean(np.isnan(ref_scores))
                ),
                "status": classify_psi(s_psi),
            }
        )

    for col in features:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue

        ref_s = ref_df[col]
        cur_s = cur_df[col]
        miss_ref = float(ref_s.isna().mean())
        miss_cur = float(cur_s.isna().mean())

        is_numeric = pd.api.types.is_numeric_dtype(ref_s) and not pd.api.types.is_bool_dtype(ref_s)
        if is_numeric:
            psi_val = numeric_psi(ref_s.to_numpy(dtype=np.float64), cur_s.to_numpy(dtype=np.float64), n_bins=n_bins)
            ks_stat, ks_pval = ks_drift(ref_s.to_numpy(dtype=np.float64), cur_s.to_numpy(dtype=np.float64))
            kind = "numeric"
        else:
            psi_val = categorical_psi(ref_s, cur_s)
            ks_stat, ks_pval = np.nan, np.nan
            kind = "categorical"

        rows.append(
            {
                "feature": col,
                "kind": kind,
                "psi": psi_val,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pval,
                "missing_rate_ref": miss_ref,
                "missing_rate_cur": miss_cur,
                "missing_rate_delta": miss_cur - miss_ref,
                "status": classify_psi(psi_val),
            }
        )

    report = pd.DataFrame(rows)
    if not report.empty:
        report = report.sort_values("psi", ascending=False).reset_index(drop=True)
    return report


def plot_drift_summary(
    drift_df: pd.DataFrame,
    ref_scores: np.ndarray,
    cur_scores: np.ndarray,
    output_path: str | Path,
    ref_label: str = "Validation",
    cur_label: str = "Test",
    top_n: int = 15,
) -> Path:
    """Save a 2-panel drift dashboard: Top-N PSI bar chart + predicted score distribution shift."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    plot_df = drift_df.head(top_n).iloc[::-1]
    colors = [
        "#d62728" if s == "ALERT" else ("#ff7f0e" if s == "WARNING" else "#1f77b4")
        for s in plot_df["status"]
    ]
    ax1.barh(plot_df["feature"], plot_df["psi"], color=colors)
    ax1.axvline(PSI_WARN_THRESHOLD, color="#ff7f0e", linestyle="--", linewidth=1.2, label="Warning (0.10)")
    ax1.axvline(PSI_ALERT_THRESHOLD, color="#d62728", linestyle="--", linewidth=1.2, label="Alert (0.25)")
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.set_title(f"Top {len(plot_df)} Features & Score Drift ({ref_label} -> {cur_label})")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.3)

    bins = np.linspace(0.0, 0.5, 41)
    ax2.hist(
        np.clip(ref_scores, 0.0, 0.5),
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"{ref_label} (mean={np.mean(ref_scores):.4f})",
    )
    ax2.hist(
        np.clip(cur_scores, 0.0, 0.5),
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"{cur_label} (mean={np.mean(cur_scores):.4f})",
    )
    score_psi = numeric_psi(ref_scores, cur_scores)
    score_ks, _ = ks_drift(ref_scores, cur_scores)
    ax2.set_xlabel("Calibrated Fraud Probability (clipped at 0.50)")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Score Distribution Shift (PSI={score_psi:.4f}, KS={score_ks:.4f})")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out