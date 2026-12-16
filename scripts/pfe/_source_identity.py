"""Resolve explicitly archived v1 source identities after the v2 layout move.

Recipes keep their immutable logical paths and genuine archived source hashes.
Every access verifies BOTH the archive and the canonical runtime, which must be
the exact mechanical relocation. Data/native/package fingerprints are unaltered.
No recipe, receipt, dataset, or global pathlib/hashlib behavior is rewritten.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.pfe._source_layout import relocate_source
from trading_system.config_paths import data_config_moves, logical_config_path, physical_config_path

ROOT = Path(__file__).resolve().parents[2]


def _layout():
    return json.loads((ROOT / "scripts/pfe/layout.json").read_text(encoding="utf-8"))


def _record(path, layout):
    path = Path(path)
    absolute = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    for old, new in layout["entrypoints"].items():
        if absolute in ((ROOT / old).resolve(), (ROOT / new).resolve()):
            return old, new
    return None


def script_path(basename):
    """Resolve only a registered PFE command, never guess an executable path."""
    if Path(basename).name != basename or "\\" in basename:
        raise ValueError("Expected a registered PFE script basename")
    targets = [new for old, new in _layout()["entrypoints"].items()
               if Path(old).name == basename]
    if len(targets) != 1 or not (ROOT / targets[0]).is_file():
        raise ValueError("Unknown PFE command: " + basename)
    return ROOT / targets[0]


def archived_source(path):
    """Return the verified archive, not a substitute for executing old code."""
    layout = _layout()
    record = _record(path, layout)
    if record is None:
        raise ValueError("Not a migrated PFE source: " + str(path))
    old, new = record
    archive = ROOT / layout["archived_sources"][old]
    original = archive.read_bytes()
    if hashlib.sha256(original).hexdigest() != layout["preserved_source_sha256"][old]:
        raise ValueError("Archived source changed: " + old)
    runtime = (ROOT / new).read_bytes()
    expected = relocate_source(original.decode("utf-8"), layout["entrypoints"],
                               data_config_moves(ROOT)).encode("utf-8")
    if runtime != expected:
        raise ValueError("Runtime is not the certified mechanical relocation: " + new
                         + "; version the implementation and recipe before resuming")
    return archive


def sealed_sha256(path):
    """Hash archived source lineage, or unchanged real data/non-migrated code."""
    if _record(path, _layout()) is not None:
        path = archived_source(path)
    else:
        path = physical_config_path(path, root=ROOT)
    with Path(path).open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        return checksum.hexdigest()


def sealed_code(paths, *, style="absolute"):
    """Recipe logical origin -> verified archived hash (live hash for other code)."""
    if style not in {"absolute", "relative", "name"}:
        raise ValueError("Unknown recipe code path style")
    layout = _layout()
    result = {}
    for path in paths:
        record = _record(path, layout)
        logical = ROOT / record[0] if record else logical_path(path)
        key = str(logical) if style == "absolute" else (
            str(logical.relative_to(ROOT)) if style == "relative" else logical.name)
        if key in result:
            raise ValueError("Duplicate recipe source identity: " + key)
        result[key] = sealed_sha256(path)
    return result


def logical_path(path):
    """The registered original config path, otherwise the real absolute path."""
    return logical_config_path(path, root=ROOT).resolve()


def sealed_inputs(paths, *, style="absolute", root=None):
    """Logical input path -> actual input checksum; never use archived code here."""
    if style not in {"absolute", "relative_if_local"}:
        raise ValueError("Unknown recipe input path style")
    root = ROOT if root is None else Path(root).resolve()
    result = {}
    for path in paths:
        logical = logical_config_path(path, root=ROOT).resolve()
        key = str(logical.relative_to(root)) if (
            style == "relative_if_local" and logical.is_relative_to(root)) else str(logical)
        if key in result:
            raise ValueError("Duplicate recipe input identity: " + key)
        physical = physical_config_path(path, root=ROOT)
        with physical.open("rb") as stream:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        result[key] = checksum.hexdigest()
    return result
