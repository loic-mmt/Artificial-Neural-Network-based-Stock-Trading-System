from pathlib import Path


def test_expected_top_level_layout():
    root = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
    assert (root / "src" / "trading_system").exists()
    assert (root / "scripts").exists()
    assert (root / "data").exists()
    assert (root / "artifacts").exists()
