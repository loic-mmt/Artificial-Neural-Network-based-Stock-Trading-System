"""Actual review chronology, derived alias clocks and fail-closed tie handling."""
import hashlib
import json

import pandas as pd
import pytest

from trading_system.data import NEWS_DATABASE_READER_VERSION, load_news_database
from trading_system.data.pfe_news_reader import load_news_database as reader_v2


def at(hour):
    return f"2026-10-17T{hour:02d}:00:00Z"


def save(tmp_path, **tables):
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = []
    for name, rows in tables.items():
        path = tmp_path / (name + ".parquet")
        pd.DataFrame(rows).to_parquet(path, index=False)
        files.append(dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path / "manifest.json").write_text(json.dumps(files), encoding="utf-8")
    return tmp_path


def fact(status, hour, **extra):
    return dict(fact_id="f", review_status=status, available_at=at(hour), **extra)


def edge(status, hour, **extra):
    return dict(fact_id="f", edge_id="e", review_status=status,
                active=status == "approved", available_at=at(hour), **extra)


def test_package_entrypoint_is_versioned_reader_not_publication_legacy():
    assert NEWS_DATABASE_READER_VERSION == 2
    assert load_news_database is reader_v2


@pytest.mark.parametrize("statuses", [
    ["unreviewed", "approved", "rejected"],
    ["unreviewed", "rejected", "approved"],
])
@pytest.mark.parametrize("reverse", [False, True])
def test_real_fact_chronology_wins_when_all_projected_clocks_are_equal(tmp_path, statuses, reverse):
    facts = [fact(s, hour) for hour, s in enumerate(statuses, 1)]
    edges = [edge(s, 5) for s in statuses]
    path = save(tmp_path, facts=facts[::-1] if reverse else facts,
                graph_edges=edges[::-1] if reverse else edges)
    view = load_news_database(path, decision_at=at(6))
    expected = int(statuses[-1] == "approved")
    assert len(view["facts"]) == len(view["graph_edges"]) == expected


@pytest.mark.parametrize("cutoff, expected", [(0, 0), (1, 0), (2, 1), (3, 1), (4, 0), (5, 0)])
def test_future_review_or_rejection_is_not_leaked_to_earlier_cutoff(tmp_path, cutoff, expected):
    path = save(tmp_path,
                facts=[fact("unreviewed", 1), fact("approved", 2), fact("rejected", 4)],
                graph_edges=[edge("unreviewed", 1), edge("approved", 2), edge("rejected", 4)])
    view = load_news_database(path, decision_at=at(cutoff))
    assert len(view["facts"]) == len(view["graph_edges"]) == expected


def test_alias_availability_floor_is_not_lowered_to_fact_review_time(tmp_path):
    path = save(tmp_path, facts=[fact("unreviewed", 1), fact("approved", 2)],
                graph_edges=[edge("approved", 5), edge("unreviewed", 5)])
    before = load_news_database(path, decision_at=at(4))
    assert len(before["facts"]) == 1 and before["graph_edges"].empty
    after = load_news_database(path, decision_at=at(5))
    assert after["graph_edges"].available_at.tolist() == [at(5)]


def test_future_fact_cannot_authorize_earlier_inconsistent_projection(tmp_path):
    path = save(tmp_path, facts=[fact("approved", 5)], graph_edges=[edge("approved", 1)])
    assert load_news_database(path, decision_at=at(4))["graph_edges"].empty


@pytest.mark.parametrize("reverse", [False, True])
def test_later_rejection_does_not_resurrect_an_old_approved_projection(tmp_path, reverse):
    # The later rejected projection is not yet visible; its fact review IS known.
    edges = [edge("approved", 5), edge("rejected", 8)]
    path = save(tmp_path, facts=[fact("approved", 2), fact("rejected", 4)],
                graph_edges=edges[::-1] if reverse else edges)
    assert load_news_database(path, decision_at=at(6))["graph_edges"].empty


@pytest.mark.parametrize("reverse", [False, True])
def test_two_approvals_use_latest_economic_interval_not_physical_row_order(tmp_path, reverse):
    facts = [fact("approved", 1, effective_to=None), fact("rejected", 2, effective_to=None),
             fact("approved", 3, effective_to="2027-01-01")]
    edges = [edge("approved", 5, effective_to=None), edge("rejected", 5, effective_to=None),
             edge("approved", 5, effective_to="2027-01-01")]
    path = save(tmp_path, facts=facts, graph_edges=edges[::-1] if reverse else edges)
    selected = load_news_database(path, decision_at=at(6))["graph_edges"]
    assert selected.effective_to.tolist() == ["2027-01-01"]


def test_multiple_edges_of_one_fact_are_preserved(tmp_path):
    edges = [edge(s, 4) | {"edge_id": e}
             for e in ("a", "b") for s in ("approved", "unreviewed")]
    path = save(tmp_path, facts=[fact("unreviewed", 1), fact("approved", 2)], graph_edges=edges)
    assert set(load_news_database(path, decision_at=at(5))["graph_edges"].edge_id) == {"a", "b"}


@pytest.mark.parametrize("statuses", [["approved", "rejected"], ["rejected", "approved"]])
def test_simultaneous_conflicting_reviews_fail_closed_without_fact_history(tmp_path, statuses):
    path = save(tmp_path, graph_edges=[edge(s, 1) for s in statuses])
    assert load_news_database(path, decision_at=at(2))["graph_edges"].empty


@pytest.mark.parametrize("reverse", [False, True])
def test_later_unreviewed_version_does_not_inherit_an_older_approval(tmp_path, reverse):
    edges = [edge("approved", 1), edge("unreviewed", 2)]
    path = save(tmp_path, graph_edges=edges[::-1] if reverse else edges)
    assert load_news_database(path, decision_at=at(3))["graph_edges"].empty


def test_timestamps_are_compared_as_instants_not_strings(tmp_path):
    rows = [edge("approved", 17), edge("unreviewed", 17)]
    rows[1]["available_at"] = "2026-10-17T17:30:00+01:00"  # Actually 16:30 UTC.
    path = save(tmp_path, graph_edges=rows)
    assert len(load_news_database(path, decision_at=at(18))["graph_edges"]) == 1


def test_inactive_approval_wins_an_otherwise_ambiguous_active_tie(tmp_path):
    path = save(tmp_path, graph_edges=[edge("approved", 1) | {"active": False}, edge("approved", 1)])
    assert load_news_database(path, decision_at=at(2))["graph_edges"].empty


def test_unregistered_fact_reference_is_refused(tmp_path):
    path = save(tmp_path, facts=[fact("approved", 1)],
                graph_edges=[edge("approved", 2) | {"fact_id": "unknown"}])
    with pytest.raises(ValueError, match="unregistered fact"):
        load_news_database(path, decision_at=at(3))


@pytest.mark.parametrize("column", ["source_document_id", "source_id", "source_revision_id", "record_json"])
def test_mismatching_source_or_record_is_not_promoted(tmp_path, column):
    origin = dict(source_document_id="doc", source_id="source", revision_id="revision", record_json='{"x": 1}')
    projection = dict(source_document_id="doc", source_id="source", source_revision_id="revision", record_json='{"x":1}')
    projection[column] = '{"x":2}' if column == "record_json" else "different"
    path = save(tmp_path, facts=[fact("approved", 1, **origin)],
                graph_edges=[edge("approved", 2, **projection)])
    assert load_news_database(path, decision_at=at(3))["graph_edges"].empty


def test_equivalent_json_whitespace_and_derived_revision_are_supported(tmp_path):
    path = save(tmp_path,
                facts=[fact("approved", 1, revision_id="doc-revision", record_json='{"x": 1}')],
                graph_edges=[edge("approved", 2, revision_id="graph-schema:hash",
                                  source_revision_id="doc-revision", record_json='{"x":1}')])
    assert len(load_news_database(path, decision_at=at(3))["graph_edges"]) == 1


def test_reader_never_writes_archives_and_refuses_candidate_promotion(tmp_path):
    path = save(tmp_path, graph_edges=[edge("approved", 1)],
                candidates=[dict(candidate_id="c", registered_at=at(1), feature_eligible=True)])
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    assert len(load_news_database(path, decision_at=at(2))["graph_edges"]) == 1
    with pytest.raises(ValueError, match="feature-eligible"):
        load_news_database(path, decision_at=at(2), include_candidates=True)
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}


def test_duplicate_manifest_entries_are_refused(tmp_path):
    path = save(tmp_path, graph_edges=[edge("approved", 1)])
    manifest = path / "manifest.json"
    rows = json.loads(manifest.read_bytes())
    manifest.write_text(json.dumps(rows + rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate registered"):
        load_news_database(path, decision_at=at(2))


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_equal_clock_approvals_without_history_are_refused(tmp_path, reverse):
    rows = [edge("approved", 1, effective_to=None),
            edge("approved", 1, effective_to="2027-01-01")]
    path = save(tmp_path, graph_edges=rows[::-1] if reverse else rows)
    with pytest.raises(ValueError, match="Ambiguous simultaneous"):
        load_news_database(path, decision_at=at(2))


def test_identical_duplicate_versions_can_be_coalesced(tmp_path):
    path = save(tmp_path, graph_edges=[edge("approved", 1), edge("approved", 1)])
    assert len(load_news_database(path, decision_at=at(2))["graph_edges"]) == 1
