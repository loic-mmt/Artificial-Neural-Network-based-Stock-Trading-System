"""Atomic, verified stage receipts. Never silently repair old artifacts."""
from pathlib import Path
import json
import importlib.metadata
import platform

from trading_system.artifacts.multimodal_study import (
    atomic_write_json, atomic_write_text, atomic_torch_save, sha256_file, stable_digest, canonical_json,
)
from trading_system.training.feature_selection.artifacts import output_lock, verify_manifest, artifact_path
from trading_system.training.pfe_screening import read_json


def code_identity():
    root = Path(__file__).resolve().parents[4]
    paths = []
    for folder in ("src/trading_system/experiments/post_open_intraday", "src/trading_system/data/post_open_intraday",
                   "src/trading_system/training/post_open_intraday"):
        paths.extend((root / folder).glob("*.py"))
    paths += [root / name for name in ("src/trading_system/models/post_open_intraday.py",
        "scripts/training/prepare_post_open_support.py", "src/trading_system/labels/post_open_benchmark.py",
        "src/trading_system/training/post_open_panel.py", "src/trading_system/data/causal_graphs.py",
        "src/trading_system/training/financial_loss.py", "src/trading_system/training/weights.py",
        "src/trading_system/features/expanded.py", "src/trading_system/features/market.py",
        "src/trading_system/features/technical.py", "src/trading_system/training/overfitting.py",
        "src/trading_system/models/neural/gru_base.py", "src/trading_system/models/neural/config.py",
        "src/trading_system/models/multimodal_branches.py", "src/trading_system/classification.py",
        "src/trading_system/labels/volatility_position.py", "src/trading_system/labels/schema.py",
        "src/trading_system/models/neural/trainer.py", "src/trading_system/models/specs.py",
        "src/trading_system/training/pfe_screening.py",
        "src/trading_system/training/feature_selection/artifacts.py",
        "src/trading_system/pipelines/post_open_intraday.py", "scripts/training/run_post_open_intraday_benchmark.py",
        "scripts/pfe/ohlcv/build_us_hourly_pfe_features.py", "scripts/pfe/ohlcv/download_us_hourly_pfe.py",
        "src/trading_system/training/feature_selection/ranking.py",
        "src/trading_system/training/feature_selection/budgets.py")]
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(set(paths))}


def environment():
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "torch")}}


def receipt(root, name, files, metadata):
    result = {**metadata, "outputs": {str(p): sha256_file(artifact_path(root, str(p))) for p in files}}
    atomic_write_json(artifact_path(root, name), result)
    return result


def verified(root, name, signature=None):
    path = artifact_path(root, name)
    if not path.exists():
        return None
    data = read_json(path)
    if signature is not None and data["signature"] != signature:
        raise ValueError("Changed signature: " + str(path))
    verify_manifest(root, data["outputs"])
    return data


def bind_recipe(root, name, recipe):
    recipe = json.loads(canonical_json(recipe))
    path = artifact_path(root, name)
    if path.exists() and read_json(path) != recipe:
        raise ValueError("Code/configuration/inputs changed; use a new destination: " + str(root))
    if not path.exists():
        atomic_write_json(path, recipe)
    return stable_digest(recipe)
