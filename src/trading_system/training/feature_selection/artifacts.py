"""Read-only screening input and checksummed selection exports."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
import pandas as pd

from trading_system.training.pfe_screening import read_json, sha256, utc


@contextmanager
def output_lock(directory):
    """OS-released lock, including after interruption; the lock file can remain."""
    with (Path(directory) / ".lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError("Another feature-budget run owns this output") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError("Another feature-budget run owns this output") from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def artifact_path(directory, name):
    root = Path(directory).resolve()
    path = (root / name).resolve()
    if path == root or root not in path.parents:
        raise ValueError("Artifact path escapes its directory")
    return path


def verify_manifest(directory, manifest):
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Missing artifact manifest")
    for name, checksum in manifest.items():
        if sha256(artifact_path(directory, name)) != checksum:
            raise ValueError("Changed or corrupt artifact: " + name)


@dataclass
class ScreeningCache:
    directory: Path
    fingerprint: str
    values: np.ndarray
    keys: pd.DataFrame
    columns: list[dict]
    masks: list[dict]
    folds: list[dict]
    prior_selections: dict[int, list[str]]


def load_screening(directory, *, allow_non_pit=False):
    if not allow_non_pit:
        raise ValueError("Explicit exploratory non-PIT consent required")
    root = Path(directory).resolve()
    complete = read_json(root / "complete.json")
    verify_manifest(root, complete["outputs"])
    required = {"recipe.json", "columns.json", "values.npy", "sample_keys.parquet", "cache-ready.json", "report.json"}
    if not required.issubset(complete["outputs"]):
        raise ValueError("Incomplete screening manifest")
    recipe, report = read_json(root / "recipe.json"), read_json(root / "report.json")
    if recipe["configuration"]["horizon"] != 5 or report["target_horizon"] != 5:
        raise ValueError("The agreed target is five observed bars")
    registry = read_json(root / "columns.json")
    columns, masks = registry["candidates"], registry["protected_masks"]
    if not columns or any(not isinstance(r["global_block"], bool) for r in columns):
        raise ValueError("Invalid candidate roles")
    names = [r["name"] for r in columns]
    mask_names = [r["name"] for r in masks]
    if len(set(names)) != len(names) or len(set(mask_names)) != len(mask_names) or set(names) & set(mask_names):
        raise ValueError("Duplicate candidate or protected-mask names")
    values = np.load(root / "values.npy", mmap_mode="r", allow_pickle=False)
    keys = pd.read_parquet(root / "sample_keys.parquet")
    if values.shape != (len(keys), len(columns)):
        raise ValueError("Cache dimensions do not match the registry")
    if keys.duplicated(["timestamp", "ticker"]).any():
        raise ValueError("Duplicate cached sample keys")
    end = utc(report["development_end_exclusive"])
    if not pd.to_datetime(keys.timestamp, utc=True).lt(end).all():
        raise ValueError("Sample cache contains sealed-holdout timestamps")
    folds = read_json(root / "cache-ready.json")["folds"]
    if not folds:
        raise ValueError("Empty fold schedule")
    prior = {}
    for fold in folds:
        number = fold["fold"]
        if f"fold-{number}.json" not in complete["outputs"]:
            raise ValueError("Unregistered prior fold selection")
        for field in ("inner_train_end", "outer_train_end", "outer_validation_end"):
            if utc(fold[field]) > end:
                raise ValueError("Fold boundary extends beyond the development interval")
        if not utc(fold["inner_train_end"]) < utc(fold["outer_train_end"]) < utc(fold["outer_validation_end"]):
            raise ValueError("Invalid fold chronology")
        saved = read_json(root / f"fold-{number}.json")
        if any(saved[field] != fold[field] for field in ("inner_train_end", "outer_train_end", "outer_validation_end")):
            raise ValueError("Prior selector and cached fold disagree")
        selected = saved["selected_columns"]
        if len(selected) != len(set(selected)) or not set(selected).issubset(names):
            raise ValueError("Invalid prior selection")
        prior[number] = selected
    if len(prior) != len(folds):
        raise ValueError("Duplicate fold identifiers")
    return ScreeningCache(root, sha256(root / "complete.json"), values, keys, columns, masks, folds, prior)


def load_selection(directory, *, fold, budget=None, allow_non_pit=False, expected_outer_train_end=None):
    """Neural adapters consume names/roles, never an implicit second feature cap.

    Loading a selection does NOT launch training or certify historical PIT.
    """
    if not allow_non_pit:
        raise ValueError("Selection is exploratory non-PIT; explicit consent required")
    root = Path(directory).resolve()
    complete = read_json(root / "complete.json")
    verify_manifest(root, complete["outputs"])
    report = read_json(root / "report.json")
    if budget is None:
        budget = next(r["budget"] for r in report["recommendations"] if r["fold"] == fold)
    name = f"fold-{fold}/selection-{budget}.json"
    if name not in complete["outputs"]:
        raise ValueError("Requested selection is not registered")
    result = read_json(root / name)
    if result["fold"] != fold or result["budget"] != budget or result["fit_scope"] != "inner_train_only":
        raise ValueError("Selection identity/scope mismatch")
    all_names = result["selected_columns"]
    node, market = result["node_columns"], result["market_columns"]
    if (len(all_names) != budget or len(set(all_names)) != budget or set(node) & set(market)
            or (set(node) | set(market)) != set(all_names)
            or len(node) + len(market) != budget):
        raise ValueError("Invalid action/context budget partition")
    if expected_outer_train_end is not None and utc(result["outer_train_end"]) != utc(expected_outer_train_end):
        raise ValueError("Refusing a selection fitted for a different outer TRAIN")
    return result
