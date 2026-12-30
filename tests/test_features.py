import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    FraudFeaturePreprocessor,
    add_causal_velocity_features,
    add_stateless_features,
)


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "TransactionDT": [1000, 1000, 2000, 10_000, 100_000],
            "TransactionAmt": [10.0, 20.0, 30.0, 60.0, 100.0],
            "isFraud": [0, 1, 0, 1, 0],
            "card1": [9500, 9500, 9500, 9500, 9500],
            "card2": [321.0, 321.0, 321.0, 321.0, np.nan],
            "addr1": [204.0, 204.0, 204.0, 204.0, 204.0],
            "P_emaildomain": ["gmail.com", "hotmail.com", "yahoo.co.uk", np.nan, "gmail.com"],
            "R_emaildomain": ["gmail.com", "yahoo.com", np.nan, np.nan, "gmail.com"],
            "DeviceInfo": ["iOS Device", "Windows", "SM-G950U Build/R16NW", np.nan, "UnknownX"],
        }
    )


def test_stateless_features_extracts_domain_signals() -> None:
    df = _sample_transactions()
    out = add_stateless_features(df)

    assert out["is_micro_tx"].tolist() == [1, 0, 0, 0, 0]
    assert np.isclose(out.loc[0, "amt_log"], np.log1p(10.0))
    assert out["card_uid"].tolist()[:2] == ["9500_321_204", "9500_321_204"]
    assert out.loc[4, "card_uid"] == "9500_missing_204"
    assert out["p_email_provider"].tolist() == ["gmail", "hotmail", "yahoo", "missing", "gmail"]
    assert out["p_email_tld"].tolist() == ["com", "com", "uk", "missing", "com"]
    assert out["email_domain_match"].tolist() == [1, 0, 0, 0, 1]
    assert out["has_recipient_email"].tolist() == [1, 1, 0, 0, 1]
    assert out["device_family"].tolist() == ["ios", "windows", "samsung", "missing", "other"]
    assert out.loc[3, "row_nan_count"] == 3  # P_emaildomain, R_emaildomain, DeviceInfo


def test_causal_velocity_exact_values_and_tie_handling() -> None:
    # Rows 0 & 1 have tied timestamps (1000) -> neither must see the other!
    df = add_stateless_features(_sample_transactions())
    out = add_causal_velocity_features(df)

    # card_uid for rows 0..3 is "9500_321_204"; row 4 has a different card_uid ("9500_missing_204")
    assert out["card_uid_tx_count_1h"].tolist() == [0.0, 0.0, 2.0, 0.0, 0.0]
    assert out["card_uid_tx_count_24h"].tolist() == [0.0, 0.0, 2.0, 3.0, 0.0]

    assert np.isnan(out.loc[0, "card_uid_time_since_prev"])
    assert np.isnan(out.loc[1, "card_uid_time_since_prev"])
    assert out.loc[2, "card_uid_time_since_prev"] == 1000.0
    assert out.loc[3, "card_uid_time_since_prev"] == 8000.0

    # At row 2 (amt=30), past amounts are [10, 20] -> mean=15 -> ratio=2.0
    assert np.isclose(out.loc[2, "amt_to_card_uid_past_mean"], 2.0)
    # At row 3 (amt=60), past amounts are [10, 20, 30] -> mean=20 -> ratio=3.0
    assert np.isclose(out.loc[3, "amt_to_card_uid_past_mean"], 3.0)

    # Macro level (card1=9500 across all 5 rows): row 4 is at t=100,000, prev card1 tx was at t=10,000
    assert out.loc[4, "card1_time_since_prev"] == 90_000.0
    assert out.loc[4, "card1_tx_count_24h"] == 0.0


def test_causal_velocity_has_zero_future_leakage() -> None:
    base = add_stateless_features(_sample_transactions())
    out_original = add_causal_velocity_features(base)

    # Mutate future rows (indices 3 and 4) drastically
    mutated = base.copy()
    mutated.loc[3, "TransactionAmt"] = 999_999.0
    mutated.loc[4, "TransactionAmt"] = 888_888.0
    mutated.loc[4, "TransactionDT"] = 2_500  # Still strictly after rows 0..2

    out_mutated = add_causal_velocity_features(mutated)

    velocity_cols = [
        "card_uid_tx_count_1h",
        "card_uid_tx_count_24h",
        "card_uid_time_since_prev",
        "amt_to_card_uid_past_mean",
        "card1_tx_count_1h",
        "card1_tx_count_24h",
        "card1_time_since_prev",
    ]
    pd.testing.assert_frame_equal(
        out_original.loc[:2, velocity_cols],
        out_mutated.loc[:2, velocity_cols],
    )


def test_preprocessor_fits_only_on_train_and_handles_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "TransactionAmt": [10.0, 50.0, 20.0, 30.0],
            "isFraud": [0, 1, 0, 0],
            "card1": [100, 100, 200, 100],
            "card_uid": ["a", "a", "b", "a"],
            "ProductCD": ["W", "C", "W", "H"],
            "const_col": [7, 7, 7, 7],
            "mostly_nan_col": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    val_df = pd.DataFrame(
        {
            "TransactionID": [5, 6],
            "TransactionDT": [500, 600],
            "TransactionAmt": [25.0, 40.0],
            "isFraud": [0, 1],
            "card1": [100, 999],
            "card_uid": ["a", "unseen_uid"],
            "ProductCD": ["W", "UNSEEN_CODE"],
            "const_col": [99, 99],
            "mostly_nan_col": [1.0, 2.0],
        }
    )

    prep = FraudFeaturePreprocessor()
    with pytest.raises(RuntimeError, match="must be fitted"):
        prep.transform(val_df)

    X_train = prep.fit_transform(train_df)
    X_val = prep.transform(val_df)

    # Leakage/ID/useless columns dropped
    for forbidden in ("TransactionID", "TransactionDT", "isFraud", "card_uid", "const_col", "mostly_nan_col"):
        assert forbidden not in X_train.columns
        assert forbidden not in X_val.columns

    # Exact schema alignment
    assert list(X_train.columns) == list(X_val.columns)

    # Train-only frequency encoding: unseen card1/card_uid map to 0
    assert X_val["card1_freq"].tolist() == [3.0, 0.0]
    assert X_val["card_uid_freq"].tolist() == [3.0, 0.0]

    # Fixed categorical vocabulary: unseen category becomes NaN safely
    assert isinstance(X_val["ProductCD"].dtype, pd.CategoricalDtype)
    assert X_val.loc[0, "ProductCD"] == "W"
    assert pd.isna(X_val.loc[1, "ProductCD"])