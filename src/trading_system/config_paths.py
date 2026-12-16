"""Physical data-config locations and immutable recipe path identities.

This is an explicit file relocation map, not a version-selection policy.
It never edits configuration bytes, historical metadata or checksums.
"""
from __future__ import annotations

import json
from functools import lru_cache
import os
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def data_config_moves(root=None):
    """Read the registered map; isolated test trees need not have a migration."""
    root = ROOT if root is None else Path(root).resolve()
    return {old: new for old, new, aliases in _records(root)}


def _records(root):
    path = root / "configs/data/layout.json"
    if not path.is_file():
        return ()
    # Content-keyed validation avoids repeated filesystem scans while detecting
    # manifest edits even when timestamp/length are unchanged.
    return _validated_records(str(root), path.read_bytes())


@lru_cache(maxsize=16)
def _validated_records(root_name, payload):
    root = Path(root_name)
    layout = json.loads(payload)
    version = layout.get("version")
    if version not in (1, 2):
        raise ValueError("Unsupported data configuration layout")
    result, owners = [], {}
    config_root = PurePosixPath("configs/data")
    environment_root = PurePosixPath("requirements/pfe")
    for old, record in layout["files"].items():
        new = record["path"]
        old_path, new_path = PurePosixPath(old), PurePosixPath(new)
        status = record["status"]
        requirements = version == 2 and status == "requirements"
        expected_parent = environment_root if requirements else config_root / status
        if (old_path.is_absolute() or new_path.is_absolute()
                or ".." in old_path.parts or ".." in new_path.parts
                or "\\" in old or "\\" in new
                or old_path.parent != config_root
                or status not in ({"active", "archive", "requirements"} if version == 2 else {"active", "archive"})
                or new_path.parent != expected_parent
                or new_path.name != old_path.name
                or (requirements and new_path.suffix != ".txt")):
            raise ValueError("Invalid data configuration relocation: " + old)
        aliases = tuple(record.get("previous_paths", ())) if version == 2 else ()
        for alias in aliases:
            parsed = PurePosixPath(alias)
            if (parsed.is_absolute() or ".." in parsed.parts or "\\" in alias
                    or parsed.parent not in {config_root / "active", config_root / "archive"}
                    or parsed.name != old_path.name):
                raise ValueError("Invalid historical configuration location: " + alias)
        for relative in (old, new, *aliases):
            allowed_root = root / environment_root if relative == new and requirements else root / config_root
            if not (root / relative).resolve().is_relative_to(allowed_root):
                raise ValueError("Data configuration relocation escapes its root")
            identity = Path(relative)
            if identity in owners:
                raise ValueError("Duplicate data configuration path identity: " + relative)
            owners[identity] = old
        result.append((old, new, aliases))
    return tuple(result)


def _config_record(path, root):
    path = Path(path)
    absolute = Path(os.path.abspath(path if path.is_absolute() else root / path))
    config_root, environment_root = root / "configs/data", root / "requirements/pfe"
    if not any(absolute.is_relative_to(base) for base in (config_root, environment_root)):
        return None
    for old, new, aliases in _records(root):
        if absolute in tuple(root / name for name in (old, new, *aliases)):
            # Recheck selected targets: cached layout validation must not hide
            # a symlink introduced since the previous call.
            if any(not (root / relative).resolve().is_relative_to(
                    environment_root if relative.startswith("requirements/pfe/") else config_root)
                   for relative in (old, new, *aliases)):
                raise ValueError("Data configuration relocation escapes its root")
            return old, new
    return None


def physical_config_path(path, *, root=None):
    """Resolve a registered historical identifier; leave unrelated paths alone."""
    root = ROOT if root is None else Path(root).resolve()
    record = _config_record(path, root)
    return root / record[1] if record else Path(path)


def logical_config_path(path, *, root=None):
    """Preserve the original identifier in recipes, not a missing file alias."""
    root = ROOT if root is None else Path(root).resolve()
    record = _config_record(path, root)
    return root / record[0] if record else Path(path)
