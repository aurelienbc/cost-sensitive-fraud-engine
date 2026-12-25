from pathlib import Path
import pytest

from src.config import load_config


def test_default_config_loads_and_validates() -> None:
    cfg = load_config()
    assert cfg.seed == 42
    total = cfg.split.train_ratio + cfg.split.val_ratio + cfg.split.test_ratio
    assert total == pytest.approx(1.0)
    assert cfg.costs.manual_review_cost < cfg.costs.fp_block_cost


def test_invalid_split_ratio_raises(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "project:\n  seed: 42\n"
        "split:\n  time_col: TransactionDT\n  target_col: isFraud\n  amount_col: TransactionAmt\n"
        "  train_ratio: 0.7\n  val_ratio: 0.2\n  test_ratio: 0.2\n"
        "costs:\n  fn_fixed_cost: 50.0\n  fn_amount_multiplier: 1.0\n"
        "  fp_block_cost: 25.0\n  manual_review_cost: 12.0\n  review_catch_rate: 0.85\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(bad_cfg)