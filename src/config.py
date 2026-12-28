from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class SplitConfig:
    time_col: str
    target_col: str
    amount_col: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    embargo_days: float = 0.0

@dataclass(frozen=True)
class CostConfig:
    fn_fixed_cost: float
    fn_amount_multiplier: float
    fp_block_cost: float
    manual_review_cost: float
    review_catch_rate: float


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    split: SplitConfig
    costs: CostConfig


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    """Load and validate project configuration from YAML."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    split = SplitConfig(**raw["split"])
    total_ratio = split.train_ratio + split.val_ratio + split.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    
    if split.embargo_days < 0:
        raise ValueError(f"embargo_days must be >= 0, got {split.embargo_days}")
    
    costs = CostConfig(**raw["costs"])
    if costs.manual_review_cost <= 0 or costs.fp_block_cost <= 0:
        raise ValueError("Operational costs must be strictly positive")
    if not (0.0 < costs.review_catch_rate <= 1.0):
        raise ValueError("review_catch_rate must be in (0, 1]")

    return ProjectConfig(
        seed=int(raw["project"]["seed"]),
        split=split,
        costs=costs,
    )