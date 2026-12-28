from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_ieee_cis


def test_load_ieee_cis_left_join_and_downcast(tmp_path: Path) -> None:
    tx = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [100, 200, 300],
            "TransactionAmt": [10.5, 250.0, 4.99],
            "isFraud": [0, 1, 0],
        }
    )
    identity = pd.DataFrame(
        {
            "TransactionID": [2],
            "DeviceType": ["mobile"],
            "id_01": [-5.0],
        }
    )
    tx.to_csv(tmp_path / "train_transaction.csv", index=False)
    identity.to_csv(tmp_path / "train_identity.csv", index=False)

    df = load_ieee_cis(raw_dir=tmp_path, downcast=True)

    assert len(df) == 3
    assert df["has_identity"].tolist() == [0, 1, 0]
    assert df["TransactionAmt"].dtype == np.float32
    assert df["TransactionDT"].dtype == np.int32


def test_load_ieee_cis_rejects_duplicate_identity_ids(tmp_path: Path) -> None:
    tx = pd.DataFrame({"TransactionID": [1, 2], "TransactionAmt": [10.0, 20.0]})
    identity = pd.DataFrame({"TransactionID": [1, 1], "DeviceType": ["mobile", "desktop"]})
    tx.to_csv(tmp_path / "train_transaction.csv", index=False)
    identity.to_csv(tmp_path / "train_identity.csv", index=False)

    with pytest.raises(pd.errors.MergeError):
        load_ieee_cis(raw_dir=tmp_path)


def test_load_ieee_cis_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ieee_cis(raw_dir=tmp_path)