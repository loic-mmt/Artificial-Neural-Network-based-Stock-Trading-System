"""Physical domain layout: no root relays or dangling executable paths."""
import ast
import importlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "pyproject.toml").is_file())
LAYOUT = json.loads((ROOT / "scripts/layout.json").read_text(encoding="utf-8"))
BLOCKS = [LAYOUT["blocks"][name] for name in LAYOUT["completed_blocks"]]
SCRIPTS = {old: new for block in BLOCKS for old, new in block["scripts"].items()}
MOVES = {old: new for block in BLOCKS for moves in block.values() for old, new in moves.items()}
for domain in ("data", "news_sentiment"):
    domain_layout = json.loads((ROOT / f"scripts/{domain}/layout.json").read_text(encoding="utf-8"))
    assert not domain_layout["legacy_entrypoints"]
    for moves in domain_layout["moves"].values():
        MOVES.update(moves)
    SCRIPTS.update(domain_layout["moves"]["scripts"])


@pytest.mark.parametrize("old,new", MOVES.items())
def test_relocation_has_one_canonical_implementation(old, new):
    assert (ROOT / new).is_file()
    assert not (ROOT / old).exists()


@pytest.mark.parametrize("old,new", [(old, new) for old, new in SCRIPTS.items() if old.endswith(".py")])
def test_canonical_python_cli_imports_from_its_real_location(old, new):
    try:
        canonical = importlib.import_module(new[:-3].replace("/", "."))
    except ModuleNotFoundError as error:
        if error.name in {"torch", "streamlit"}:
            pytest.skip("Optional dependency unavailable: " + error.name)
        raise
    assert Path(canonical.__file__).resolve() == (ROOT / new).resolve()
    if hasattr(canonical, "ROOT"):
        assert canonical.ROOT == ROOT
    tree = ast.parse((ROOT / new).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Name) and node.id in {"forward", "legacy_module"}
                   for node in ast.walk(tree))


def test_scripts_root_contains_only_shared_files():
    assert {path.name for path in (ROOT / "scripts").iterdir() if path.is_file()} == {
        "README.md", "layout.json", "_bootstrap.py"}


def test_removed_dispatch_helpers_are_not_reintroduced():
    for name in ("_entrypoint_compat.py", "data/_data_compat.py",
                 "news_sentiment/_news_sentiment_compat.py", "pfe/_pfe_entrypoint.py"):
        assert not (ROOT / "scripts" / name).exists()


EXCLUDED_REPORTS = {"docs/news-research.md", "docs/deep-research-report.md", "docs/deep-research-report_2.md"}
DOCUMENTS = [p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").rglob("*.md")
             if p.relative_to(ROOT).as_posix() not in EXCLUDED_REPORTS]
DOCUMENTS += ["README.md", "scripts/README.md", "tests/README.md", "configs/data/README.md"]
DOCUMENTS += ["requirements/pfe/README.md"]
DOCUMENTS += [p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*/README.md")]


@pytest.mark.parametrize("document", sorted(set(DOCUMENTS)))
def test_documentation_source_links_resolve(document):
    page = ROOT / document
    for match in re.finditer(r"!?\[[^\]\n]*\]\(([^)\n]+)\)", page.read_text(encoding="utf-8")):
        target = match[1].strip("<>")
        if urlsplit(target).scheme or target.startswith(("#", "/")):
            continue
        path = unquote(target.split("#", 1)[0])
        resolved = (page.parent / path).resolve()
        if any(resolved.is_relative_to(ROOT / name) for name in ("artifacts", "data", ".cache")):
            continue  # Optional local outputs, never fabricated to satisfy a link.
        assert not path or resolved.exists(), (document, target)
