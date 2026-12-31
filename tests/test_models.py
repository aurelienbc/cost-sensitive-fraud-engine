from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    FraudFeaturePreprocessor,
    add_causal_velocity_features,
    add_stateless_features,
)
from src.models import (
    FraudModelBundle,
    ProbabilityCalibrator,
    compute_binary_metrics,
    temporal_calibration_split,
    train_lgbm_baseline,
)


def _synthetic_fraud_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amt = rng.exponential(scale=80.0, size=n)
    card1 = rng.integers(1000, 1050, size=n)
    product = rng.choice(["W", "C", "H"], size=n, p=[0.7, 0.2, 0.1])
    logits = -3.0 + 0.015 * amt + 1.8 * (product == "C")
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)

    return pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(1, n + 1) * 600,
            "TransactionAmt": amt,
            "isFraud": y,
            "ProductCD": product,
            "card1": card1,
            "card2": rng.choice([111.0, 222.0, np.nan], size=n),
            "addr1": rng.choice([200.0, 300.0, np.nan], size=n),
            "P_emaildomain": rng.choice(["gmail.com", "hotmail.com", np.nan], size=n),
            "R_emaildomain": rng.choice(["gmail.com", np.nan], size=n),
            "DeviceInfo": rng.choice(["iOS Device", "Windows", np.nan], size=n),
        }
    )


def test_temporal_calibration_split_is_chronological_and_keeps_ties() -> None:
    df = pd.DataFrame(
        {
            "TransactionDT": [100, 200, 300, 400, 400, 500, 600],
            "isFraud": [0, 0, 1, 0, 1, 0, 1],
        }
    )
    fit_df, cal_df = temporal_calibration_split(df, cal_ratio=0.25)

    assert fit_df["TransactionDT"].max() < cal_df["TransactionDT"].min()
    assert len(fit_df) + len(cal_df) == len(df)


def test_probability_calibrator_improves_miscalibrated_scores() -> None:
    rng = np.random.default_rng(7)
    true_p = rng.uniform(0.02, 0.40, size=2000)
    y = (rng.random(2000) < true_p).astype(int)

    # Deliberately overconfident probabilities (pushed toward extremes)
    raw_logits = np.log(true_p / (1.0 - true_p)) * 2.5 + 1.0
    miscalibrated_p = 1.0 / (1.0 + np.exp(-raw_logits))

    p_fit, y_fit = miscalibrated_p[:1000], y[:1000]
    p_eval, y_eval = miscalibrated_p[1000:], y[1000:]

    raw_metrics = compute_binary_metrics(y_eval, p_eval)

    for method in ("sigmoid", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(p_fit, y_fit)
        cal_p = cal.transform(p_eval)
        assert np.all((cal_p >= 0.0) & (cal_p <= 1.0))

        cal_metrics = compute_binary_metrics(y_eval, cal_p)
        assert cal_metrics["log_loss"] < raw_metrics["log_loss"]
        assert cal_metrics["brier_score"] < raw_metrics["brier_score"]

    with pytest.raises(RuntimeError, match="must be fitted"):
        ProbabilityCalibrator(method="sigmoid").transform(p_eval)


def test_train_lgbm_and_bundle_roundtrip(tmp_path: Path) -> None:
    df = _synthetic_fraud_df(n=300)
    df = add_stateless_features(df)
    df = add_causal_velocity_features(df)

    train_df = df.iloc[:240]
    val_df = df.iloc[240:]
    fit_df, cal_df = temporal_calibration_split(train_df, cal_ratio=0.2)

    prep = FraudFeaturePreprocessor()
    X_fit = prep.fit_transform(fit_df)
    X_cal = prep.transform(cal_df)

    model = train_lgbm_baseline(
        X_fit=X_fit,
        y_fit=fit_df["isFraud"].to_numpy(),
        X_cal=X_cal,
        y_cal=cal_df["isFraud"].to_numpy(),
        params={"n_estimators": 30, "min_child_samples": 10},
        early_stopping_rounds=10,
    )

    cal_raw = model.predict_proba(X_cal)[:, 1]
    calibrator = ProbabilityCalibrator(method="sigmoid").fit(cal_raw, cal_df["isFraud"].to_numpy())

    bundle = FraudModelBundle(
        preprocessor=prep,
        model=model,
        calibrator=calibrator,
        metadata={"tag": "unit_test"},
    )
    preds_before = bundle.predict_proba(val_df)
    assert preds_before.shape == (len(val_df),)
    assert np.all((preds_before >= 0.0) & (preds_before <= 1.0))

    saved_path = bundle.save(tmp_path / "bundle.joblib")
    reloaded = FraudModelBundle.load(saved_path)
    preds_after = reloaded.predict_proba(val_df)

    np.testing.assert_allclose(preds_before, preds_after)