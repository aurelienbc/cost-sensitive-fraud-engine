from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.data.loader import load_ieee_cis
from src.data.splitter import temporal_train_val_test_split


def main() -> None:
    cfg = load_config()
    print("Loading IEEE-CIS raw data...")
    df = load_ieee_cis()
    mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
    print(f"Loaded shape: {df.shape} | RAM: {mem_mb:.1f} MB\n")

    split = temporal_train_val_test_split(df, cfg.split)

    print("=== 1. TEMPORAL SPLIT OVERVIEW ===")
    for name, part in [("Train", split.train), ("Val", split.val), ("Test", split.test)]:
        days = (part["TransactionDT"].max() - part["TransactionDT"].min()) / 86400
        fraud_rate = part["isFraud"].mean()
        total_fraud_amt = part.loc[part["isFraud"] == 1, "TransactionAmt"].sum()
        print(
            f"{name:5s} | n={len(part):7,d} | span={days:5.1f}d | "
            f"fraud_rate={fraud_rate:.2%} | fraud_volume=${total_fraud_amt:,.0f}"
        )

    # All exploratory analysis strictly on TRAIN to avoid test leakage
    tr = split.train

    print("\n=== 2. IDENTITY PRESENCE vs FRAUD (TRAIN) ===")
    print(tr.groupby("has_identity")["isFraud"].agg(["count", "mean"]))

    print("\n=== 3. PRODUCT CODE vs FRAUD (TRAIN) ===")
    print(tr.groupby("ProductCD")["isFraud"].agg(["count", "mean"]).sort_values("mean", ascending=False))

    print("\n=== 4. TRANSACTION AMOUNT (TRAIN) ===")
    amt_stats = tr.groupby("isFraud")["TransactionAmt"].describe(percentiles=[0.1, 0.5, 0.9, 0.99])
    print(amt_stats[["count", "mean", "10%", "50%", "90%", "99%", "max"]].round(2))
    micro_rate = tr.assign(is_micro=tr["TransactionAmt"] < 15).groupby("is_micro")["isFraud"].agg(["count", "mean"])
    print("\nMicro-transactions (< $15, card-testing hypothesis):")
    print(micro_rate)

    print("\n=== 5. DEVICE TYPE & TOP EMAIL DOMAINS (TRAIN) ===")
    print(tr.groupby("DeviceType", dropna=False)["isFraud"].agg(["count", "mean"]))
    top_emails = tr["P_emaildomain"].value_counts(dropna=False).head(8).index
    print(
        tr[tr["P_emaildomain"].isin(top_emails)]
        .groupby("P_emaildomain", dropna=False)["isFraud"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )

    print("\n=== 6. ENTITY CARDINALITY FOR VELOCITY FEATURES (TRAIN) ===")
    for col in ["card1", "card2", "addr1", "P_emaildomain", "DeviceInfo"]:
        nunique = tr[col].nunique(dropna=True)
        missing_pct = tr[col].isna().mean()
        avg_tx = tr[col].notna().sum() / max(nunique, 1)
        print(f"{col:15s} | missing={missing_pct:5.1%} | unique={nunique:6,d} | avg_tx/entity={avg_tx:6.1f}")

    print("\n=== 7. COLUMN FAMILIES & MISSINGNESS (TRAIN) ===")
    families = {
        "card*": [c for c in tr.columns if c.startswith("card")],
        "addr/dist": [c for c in tr.columns if c.startswith(("addr", "dist"))],
        "C* (counts)": [c for c in tr.columns if c.startswith("C") and c[1:].isdigit()],
        "D* (timedeltas)": [c for c in tr.columns if c.startswith("D") and c[1:].isdigit()],
        "M* (matches)": [c for c in tr.columns if c.startswith("M") and c[1:].isdigit()],
        "V* (Vesta)": [c for c in tr.columns if c.startswith("V") and c[1:].isdigit()],
        "id_*": [c for c in tr.columns if c.startswith("id_")],
    }
    for label, cols in families.items():
        avg_na = tr[cols].isna().mean().mean() if cols else 0.0
        print(f"{label:16s} | n_cols={len(cols):3d} | avg_missing={avg_na:5.1%}")


if __name__ == "__main__":
    main()