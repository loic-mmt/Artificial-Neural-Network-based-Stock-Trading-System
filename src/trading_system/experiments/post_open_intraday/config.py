"""Frozen study contract and independent training budget."""
from dataclasses import dataclass, asdict
from pathlib import Path
import itertools
import json

import pandas as pd


@dataclass(frozen=True)
class StudyConfig:
    start: str = "2025-10-14"
    development_end: str = "2026-07-14"
    holdout_end: str = "2026-10-14"
    context_sessions: int = 60
    features: int = 1024
    baseline_features: int = 32
    horizon: int = 10
    volatility_window: int = 20
    long_threshold: float = 1.
    short_threshold: float = 1.5
    exit_threshold: float = .25
    min_holding_period: int = 5
    gap_sessions: int = 5
    n_folds: int = 3
    initial_train_fraction: float = .5
    inner_val_fraction: float = .2
    graph_lookback: int = 252
    graph_neighbors: int = 5
    graph_rebalance: int = 20
    correlation: float = .98
    z_clip: float = 12.
    cost_bps: float = 5.
    price_source: str = "historical_daily"
    seeds: tuple = (1, 7, 19)
    minute_dir: str = "data/external/lse/us-minute-20251014-20261014-v1"
    hourly_dir: str = "data/external/lse/us-hourly-20261014"
    daily_context: str = "data/processed/us_market_context_daily.parquet"
    daily_metadata: str = "data/processed/mt5_stocks_us_daily_clean.parquet"
    pfe_python: str = ".cache/pfe-hourly-venv/Scripts/python.exe"
    pfe_checkout: str = ".cache/PFE"

    def __post_init__(self):
        if not pd.Timestamp(self.start) < pd.Timestamp(self.development_end) < pd.Timestamp(self.holdout_end):
            raise ValueError("Invalid development/holdout chronology")
        for name in ("context_sessions", "features", "baseline_features", "horizon", "volatility_window",
                     "min_holding_period", "n_folds", "graph_lookback", "graph_neighbors", "graph_rebalance"):
            x = getattr(self, name)
            if isinstance(x, bool) or not isinstance(x, int) or x < 1:
                raise ValueError("Invalid positive integer: " + name)
        if self.features < 2 or self.baseline_features < 2 or self.gap_sessions < 0:
            raise ValueError("Budgets must include one mandatory open_gap")
        if not 0 < self.initial_train_fraction < 1 or not 0 < self.inner_val_fraction < .5:
            raise ValueError("Invalid CV fractions")
        if not 0 < self.correlation <= 1 or not 0 < self.z_clip < 1e3 or not 0 <= self.cost_bps < 10000:
            raise ValueError("Invalid numeric guard or cost")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(type(x) is not int or x < 0 for x in self.seeds):
            raise ValueError("Seeds must be unique nonnegative integers")
        if self.price_source not in ("historical_daily", "minute_strict"):
            raise ValueError("Unknown canonical price source")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 300
    patience: int = 20
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    hidden_size: int = 32
    gru_layers: int = 2
    dropout: float = .5
    weight_decay: float = 1e-3
    gnn_weight_decay: float = 1e-5
    asset_batch: int = 8
    gradient_clip: float = 1.
    device: str = "auto"

    def __post_init__(self):
        for name in ("epochs", "patience", "hidden_size", "gru_layers", "asset_batch"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Invalid training budget: " + name)
        if (self.device not in ("auto", "cpu", "cuda") or not 0 <= self.dropout < 1
                or not self.learning_rate > 0 or not self.min_delta >= 0
                or not self.weight_decay >= 0 or not self.gnn_weight_decay >= 0 or not self.gradient_clip > 0):
            raise ValueError("Invalid training configuration")


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    study = dict(data["study"])
    if "seeds" in study:
        study["seeds"] = tuple(study["seeds"])
    return StudyConfig(**study), TrainConfig(**data.get("training", {}))


def tasks(config):
    return [{"fold": f, "seed": s, "condition": c, "objective": o, "model": m}
            for f, s, c, o, m in itertools.product(range(config.n_folds), config.seeds,
                ("daily32", "hourly1024"), ("cross_entropy", "financial"), ("gru", "gnn", "fusion"))]


def task_name(task):
    return f"fold-{task['fold']}/seed-{task['seed']}/{task['condition']}/{task['objective']}/{task['model']}"
