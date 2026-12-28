from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from src.config import SplitConfig


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def validate_transaction_schema(df: pd.DataFrame, split_cfg: SplitConfig) -> None:
    """Validate required columns, null constraints, and value domains."""
    required = {split_cfg.time_col, split_cfg.target_col, split_cfg.amount_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input DataFrame is empty")

    for col in sorted(required):
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values")

    if (df[split_cfg.amount_col] < 0).any():
        raise ValueError(f"Column '{split_cfg.amount_col}' contains negative amounts")

    unique_targets = set(df[split_cfg.target_col].unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            f"Target column '{split_cfg.target_col}' must be binary {{0, 1}}, got {unique_targets}"
        )


def temporal_train_val_test_split(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
) -> TemporalSplit:
    """Split transactions strictly chronologically with zero timestamp overlap across sets."""
    validate_transaction_schema(df, split_cfg)

    if len(df) < 3:
        raise ValueError("Need at least 3 rows to create train/val/test splits")

    time_col = split_cfg.time_col
    ordered = df.sort_values(by=time_col, kind="mergesort").reset_index(drop=True)
    n = len(ordered)

    train_idx = max(1, int(n * split_cfg.train_ratio))
    val_idx = max(train_idx + 1, int(n * (split_cfg.train_ratio + split_cfg.val_ratio)))
    if val_idx >= n:
        raise ValueError("Not enough rows to form non-empty train, val, and test splits")

    t_train_end = ordered[time_col].iloc[train_idx - 1]
    t_val_end = ordered[time_col].iloc[val_idx - 1]
    embargo_seconds = split_cfg.embargo_days * 86_400

    train_df = ordered[ordered[time_col] <= t_train_end].copy().reset_index(drop=True)
    val_df = (
        ordered[
            (ordered[time_col] > t_train_end + embargo_seconds)
            & (ordered[time_col] <= t_val_end)
        ]
        .copy()
        .reset_index(drop=True)
    )
    test_df = (
        ordered[ordered[time_col] > t_val_end + embargo_seconds]
        .copy()
        .reset_index(drop=True)
    )

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Cannot create strictly non-overlapping temporal splits: "
            "embargo gap too large or too many tied timestamps at split boundaries"
        )

    return TemporalSplit(train=train_df, val=val_df, test=test_df)