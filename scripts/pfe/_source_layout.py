"""Mechanical v2 relocation, shared by the migration and its provenance checks.

No feature formula, request, availability rule or artifact format is changed.
Sealed source references explicitly identify archived v1 sources, not v2 bytes.
"""
from __future__ import annotations

import ast
import re


def relocate_source(text, mapping, config_mapping=None):
    """Deterministically relocate a v1 implementation without business edits."""
    modules = {old[:-3].split("/")[-1]: new[:-3].replace("/", ".")
               for old, new in mapping.items() if old.endswith(".py")}
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    changes = []
    for node in ast.walk(tree):
        replacement = None
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            original = ast.get_source_segment(text, node)
            replacement = original.replace("from " + node.module + " import",
                                           "from " + modules[node.module] + " import", 1)
        elif isinstance(node, ast.Import) and any(a.name in modules for a in node.names):
            replacement = "import " + ", ".join(
                modules[a.name] + " as " + (a.asname or a.name) if a.name in modules
                else a.name + (" as " + a.asname if a.asname else "") for a in node.names)
        if replacement is not None:
            # Import statements here contain ASCII only; AST byte columns agree.
            start = offsets[node.lineno - 1] + node.col_offset
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            changes.append((start, end, replacement))
    for start, end, replacement in sorted(changes, reverse=True):
        text = text[:start] + replacement + text[end:]

    # Literal executable/dependency paths. Historical FROZEN keys are evidence,
    # not executable paths, and retain their original logical names.
    frozen = re.search(r"(?ms)^FROZEN = \{.*?^\}", text)
    frozen_text = frozen.group() if frozen else None
    if frozen:
        text = text[:frozen.start()] + "__FROZEN_SOURCE_KEYS__" + text[frozen.end():]
    for old, new in mapping.items():
        text = text.replace(old, new)
    for old, new in (config_mapping or {}).items():
        text = text.replace(old, new)
    if frozen_text:
        text = text.replace("__FROZEN_SOURCE_KEYS__", frozen_text)

    text = text.replace("Path(__file__).resolve().parents[1]", "_REPO_ROOT")
    text = text.replace("str(root/'scripts'/STAGES[name])", "str(script_path(STAGES[name]))")
    text = text.replace("str(ROOT/'scripts'/script)", "str(script_path(script))")
    text = text.replace('sha256(ROOT / "scripts" / name)', 'sealed_sha256(script_path(name))')

    # Stable recipe lineage is an archived-source identity, never a false hash
    # of the canonical runtime. The latter is checked against this transform.
    text = re.sub(r"(?:original\.)?sha256\((Path\((?:original\.)?__file__\)|__file__)\)",
                  r"sealed_sha256(\1)", text)
    text = re.sub(r"sha256\((ROOT\s*/\s*[\"']scripts/pfe/[^\"']+[\"'])\)",
                  r"sealed_sha256(\1)", text)
    text = text.replace('code={str(Path(p).resolve()): sha256(p) for p in code_paths}',
                        'code=sealed_code(code_paths)')
    text = text.replace('code={str(p.relative_to(ROOT)): sha256(p) for p in code}',
                        'code=sealed_code(code, style="relative")')
    text = text.replace('code={str(path.relative_to(ROOT)): eg.file_sha256(path) for path in code}',
                        'code=sealed_code(code, style="relative")')
    text = text.replace('sources={p.name: sha256(p) for p in code}',
                        'sources=sealed_code(code, style="name")')
    text = text.replace('{str(p.relative_to(ROOT)): sha256(p) for p in [*files_in, *code]}',
                        'sealed_code([*files_in, *code], style="relative")')
    text = text.replace('{str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / "src/trading_system/data/news_research.py"]}',
                        'sealed_code([Path(__file__), ROOT / "src/trading_system/data/news_research.py"], style="relative")')
    text = re.sub(r"(?<![\w.])(?:eg\.file_)?sha256\((ROOT\s*/\s*name)\)",
                  r"sealed_sha256(\1)", text)
    text = re.sub(r"(?<![\w.])sha256\((name|path)\)(?=!=expected)",
                  r"sealed_sha256(\1)", text)
    text = text.replace('docs/src/us-pfe-completion.md', 'docs/src/pfe/us-pfe-completion.md')
    # Physical configuration moves retain their original recipe identifiers.
    text = text.replace('inputs={str(Path(p).resolve()): sha256(p) for p in inputs}',
                        'inputs=sealed_inputs(inputs)')
    text = text.replace('inputs={str(path.resolve()): eg.file_sha256(path) for path in inputs}',
                        'inputs=sealed_inputs(inputs)')
    text = text.replace('inputs={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.resolve()): sha256(p) for p in inputs}',
                        'inputs=sealed_inputs(inputs, style="relative_if_local", root=ROOT)')
    text = text.replace('config_key = str(Path(curation_path).resolve())',
                        'config_key = str(logical_path(curation_path))')
    text = text.replace('{str(p.relative_to(ROOT)): sha256(p) for p in files}',
                        'sealed_code(files, style="relative")')

    tree = ast.parse(text)
    body = tree.body
    insertion = 0
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        insertion = body[0].end_lineno
    for node in body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insertion = node.end_lineno
    bootstrap = '''
# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path
'''
    lines = text.splitlines(keepends=True)
    lines.insert(insertion, bootstrap)
    return "".join(lines)
