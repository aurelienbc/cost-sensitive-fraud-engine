from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring import (
    categorical_psi,
    classify_psi,
    compute_drift_report,
    ks_drift,
    numeric_psi,
    plot_drift_summary,
)


def test_numeric_psi_and_ks_distinguish_stable_vs_shifted() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=5000)
    cur_stable = rng.normal(loc=0.0, scale=1.0, size=5000)
    cur_shifted = rng.normal(loc=1.5, scale=1.0, size=5000)

    psi_stable = numeric_psi(ref, cur_stable)
    psi_shifted = numeric_psi(ref, cur_shifted)
    ks_stable, _ = ks_drift(ref, cur_stable)
    ks_shifted, pval_shifted = ks_drift(ref, cur_shifted)

    assert classify_psi(psi_stable) == "OK"
    assert psi_stable < 0.05
    assert classify_psi(psi_shifted) == "ALERT"
    assert psi_shifted > 0.25
    assert ks_shifted > ks_stable + 0.3
    assert pval_shifted < 1e-6

    # Constant / zero-inflated edge case must not raise
    zeros = np.zeros(500)
    assert numeric_psi(zeros, zeros) < 1e-9


def test_numeric_psi_detects_missingness_spike() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=2000)
    cur = rng.normal(0.0, 1.0, size=2000)
    cur[:800] = np.nan  # 40% pipeline outage

    psi_val = numeric_psi(ref, cur)
    assert classify_psi(psi_val) == "ALERT"


def test_categorical_psi_handles_unseen_and_shift() -> None:
    rng = np.random.default_rng(11)
    ref = pd.Series(rng.choice(["W", "C", "H"], size=3000, p=[0.7, 0.2, 0.1]))
    cur_same = pd.Series(rng.choice(["W", "C", "H"], size=3000, p=[0.7, 0.2, 0.1]))
    cur_shift = pd.Series(rng.choice(["W", "C", "NEW_PROD"], size=3000, p=[0.2, 0.3, 0.5]))

    assert classify_psi(categorical_psi(ref, cur_same)) == "OK"
    assert classify_psi(categorical_psi(ref, cur_shift)) == "ALERT"


def test_compute_drift_report_and_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n = 1000
    ref_df = pd.DataFrame(
        {
            "amt": rng.exponential(80.0, size=n),
            "product": rng.choice(["W", "C"], size=n, p=[0.8, 0.2]),
        }
    )
    cur_df = pd.DataFrame(
        {
            "amt": rng.exponential(250.0, size=n),  # major shift
            "product": rng.choice(["W", "C"], size=n, p=[0.8, 0.2]),
        }
    )
    ref_scores = rng.beta(1.0, 20.0, size=n)
    cur_scores = rng.beta(1.0, 20.0, size=n)

    report = compute_drift_report(
        ref_df=ref_df,
        cur_df=cur_df,
        features=["amt", "product"],
        ref_scores=ref_scores,
        cur_scores=cur_scores,
    )

    assert len(report) == 3
    assert report.iloc[0]["feature"] == "amt"
    assert report.iloc[0]["status"] == "ALERT"
    assert "__PREDICTED_SCORE__" in set(report["feature"])

    out_png = plot_drift_summary(
        drift_df=report,
        ref_scores=ref_scores,
        cur_scores=cur_scores,
        output_path=tmp_path / "drift.png",
    )
    assert out_png.exists()
    assert out_png.stat().st_size > 0