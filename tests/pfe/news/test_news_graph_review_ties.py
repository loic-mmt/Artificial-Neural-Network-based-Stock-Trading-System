"""The versioned reader resolves equal graph clocks without changing archives."""
import hashlib
import json

import pandas as pd
import pytest

from trading_system.data.pfe_news_reader import load_news_database


@pytest.mark.parametrize("reverse", [False, True])
def test_same_clock_graph_review_is_not_lost_when_extraction_row_sorts_last(tmp_path, reverse):
    # New alias knowledge can clamp BOTH versions to the same graph clock.
    # Row order must not substitute for the actual review state/history.
    rows = [dict(fact_id="fact:one", edge_id="edge:one",
                 available_at="2026-10-17T17:00:00Z", review_status=status, active=active)
            for status, active in [("approved", True), ("unreviewed", False)]]
    path = tmp_path / "graph_edges.parquet"
    pd.DataFrame(rows[::-1] if reverse else rows).to_parquet(path, index=False)
    (tmp_path / "manifest.json").write_text(json.dumps([
        dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    ]), encoding="utf-8")
    view = load_news_database(tmp_path, decision_at="2026-10-18T00:00:00Z")
    assert len(view["graph_edges"]) == 1
    assert view["graph_edges"].iloc[0].review_status == "approved"
