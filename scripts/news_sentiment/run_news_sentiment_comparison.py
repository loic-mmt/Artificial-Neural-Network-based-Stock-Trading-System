import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap

from trading_system.pipelines.compare_news_sentiment import main


if __name__ == "__main__":
    main()
