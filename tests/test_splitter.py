import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.splitter import temporal_train_val_test_split, validate_transaction_schema


def _make_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "TransactionDT": np.arange(n, dtype=int) * 10,
            "TransactionAmt": rng.uniform(5.0, 500.0, size=n).round(2),
            "isFraud": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
            "card1": rng.integers(1000, 9999, size=n),
        }
    )


def test_temporal_split_enforces_strict_chronological_order() -> None:
    cfg = load_config()
    df = _make_df(100).sample(frac=1.0, random_state=7).reset_index(drop=True)

    split = temporal_train_val_test_split(df, cfg.split)

    assert len(split.train) == 70
    assert len(split.val) == 15
    assert len(split.test) == 15
    assert split.train["TransactionDT"].max() < split.val["TransactionDT"].min()
    assert split.val["TransactionDT"].max() < split.test["TransactionDT"].min()


def test_temporal_split_keeps_tied_timestamps_together() -> None:
    cfg = load_config()
    df = _make_df(100)
    boundary_ts = int(df.loc[69, "TransactionDT"])
    df.loc[70, "TransactionDT"] = boundary_ts
    df.loc[71, "TransactionDT"] = boundary_ts

    split = temporal_train_val_test_split(df, cfg.split)

    assert len(split.train) + len(split.val) + len(split.test) == 100
    assert len(split.train) == 72
    assert split.train["TransactionDT"].max() < split.val["TransactionDT"].min()
    assert split.val["TransactionDT"].max() < split.test["TransactionDT"].min()


def test_schema_validation_rejects_invalid_inputs() -> None:
    cfg = load_config()
    df = _make_df(20)

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_transaction_schema(df.drop(columns=["TransactionDT"]), cfg.split)

    bad_amt = df.copy()
    bad_amt.loc[0, "TransactionAmt"] = -10.0
    with pytest.raises(ValueError, match="negative amounts"):
        validate_transaction_schema(bad_amt, cfg.split)

    bad_target = df.copy()
    bad_target.loc[0, "isFraud"] = 2
    with pytest.raises(ValueError, match="must be binary"):
        validate_transaction_schema(bad_target, cfg.split)

    bad_null = df.copy()
    bad_null["TransactionDT"] = bad_null["TransactionDT"].astype(float)
    bad_null.loc[3, "TransactionDT"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_transaction_schema(bad_null, cfg.split)