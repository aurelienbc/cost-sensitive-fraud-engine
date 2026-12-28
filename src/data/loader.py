from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64/int64 columns to float32/int32 to reduce RAM footprint."""
    if df.empty:
        return df.copy()

    result = df.copy()
    float_cols = result.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        result[float_cols] = result[float_cols].astype(np.float32)

    int_cols = result.select_dtypes(include=["int64"]).columns
    i32_min, i32_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    for col in int_cols:
        col_min, col_max = result[col].min(), result[col].max()
        if i32_min <= col_min and col_max <= i32_max:
            result[col] = result[col].astype(np.int32)

    return result


def load_ieee_cis(
    raw_dir: Path | str = Path("data/raw"),
    nrows: int | None = None,
    downcast: bool = True,
) -> pd.DataFrame:
    """Load and left-join IEEE-CIS transaction and identity tables on TransactionID."""
    raw_path = Path(raw_dir)
    tx_path = raw_path / "train_transaction.csv"
    id_path = raw_path / "train_identity.csv"

    if not tx_path.exists():
        raise FileNotFoundError(f"Missing transaction file: {tx_path}")
    if not id_path.exists():
        raise FileNotFoundError(f"Missing identity file: {id_path}")

    tx = pd.read_csv(tx_path, nrows=nrows)
    identity = pd.read_csv(id_path)

    merged = pd.merge(
        tx,
        identity,
        on="TransactionID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    merged["has_identity"] = (merged.pop("_merge") == "both").astype(np.int8)

    if downcast:
        merged = downcast_numeric(merged)

    return merged