"""Read-only news reader v2; publication's fingerprinted v1 module stays intact.

Derived graph availability includes alias knowledge. It is NOT a review-version
clock: several versions can share it. Use the visible fact history to resolve
reviews, then apply derived availability without rewriting either clock.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .news_research_ingestion import digest_file, verify_files


READER_VERSION = 2
_REVIEW_ORDER = {"unreviewed": 0, "approved": 1, "rejected": 2}
_TABLES = (
    "articles", "article_entity_links", "article_ticker_links", "facts", "events",
    "event_entity_links", "statements", "graph_nodes", "graph_edges", "source_qualification_notes",
)
_CANDIDATE_TABLES = ("candidates", "candidate_review", "candidate_sources", "source_inventory")


def _clock(values):
    return pd.to_datetime(values, utc=True, format="mixed")


def _visible(frame, cutoff):
    for column in ("available_at", "registered_at"):
        if column in frame:
            return frame.loc[_clock(frame[column]) <= cutoff].copy()
    return frame.copy()


def _latest(frame, keys):
    """Explicit reviews outrank extraction only at an equal knowledge clock.

    Rejection wins a simultaneous approval/rejection conflict (fail closed).
    A later extraction does not inherit an older approval. Inactive wins an
    otherwise equal active/inactive conflict. Never depend on input row order.
    """
    if frame.empty:
        return frame.copy()
    if "available_at" not in frame:
        raise ValueError("Reviewed news versions require available_at")
    rank = frame.review_status.map(_REVIEW_ORDER)
    if rank.isna().any():
        raise ValueError("Unknown news review status")
    order = frame[keys].copy()
    order["_clock"] = _clock(frame.available_at)
    order["_review"] = rank
    order["_inactive"] = ~frame.active.fillna(False).astype(bool) if "active" in frame else False
    order["_row"] = frame.index
    order = order.sort_values(["_clock", "_review", "_inactive"], kind="stable")
    winners = order.drop_duplicates(keys, keep="last")
    controls = [*keys, "_clock", "_review", "_inactive"]
    tied = order.merge(winners[controls], on=controls, how="inner", validate="many_to_one")
    ambiguous = tied.loc[tied.duplicated(keys, keep=False)]
    for _, group in ambiguous.groupby(keys, dropna=False):
        candidates = frame.loc[group._row.tolist()].copy()
        candidates["available_at"] = _clock(candidates.available_at)
        first = candidates.iloc[[0]].reset_index(drop=True)
        if any(not first.equals(candidates.iloc[[i]].reset_index(drop=True))
               for i in range(1, len(candidates))):
            raise ValueError("Ambiguous simultaneous news versions; authoritative review history required")
    selected = winners.index
    # Output order is deterministic too; version selection never alters data.
    return frame.loc[selected].sort_values(keys, kind="stable").copy()


def _same_record(left, right):
    if isinstance(left, str) and isinstance(right, str):
        return json.loads(left) == json.loads(right)
    return left is None and right is None


def _same_optional(left, right):
    if pd.isna(left) or pd.isna(right):
        return bool(pd.isna(left) and pd.isna(right))
    return left == right


def _project_versions(frame, latest_facts, all_fact_ids):
    """Match a projection to its authoritative, actually known fact version.

    Matching status alone is insufficient: two approvals may have different
    economic intervals. Origin revisions and records must also agree. Missing
    future versions do not allow an earlier approval to survive a later rejection.
    """
    if frame.empty:
        return frame.copy()
    if not set(frame.fact_id) <= all_fact_ids:
        raise ValueError("Derived news table references an unregistered fact")
    latest = latest_facts.set_index("fact_id", verify_integrity=True)
    keep = []
    for row in frame.to_dict("records"):
        fact_id = row["fact_id"]
        if fact_id not in latest.index:
            keep.append(False)  # Source fact not known at this cutoff.
            continue
        fact = latest.loc[fact_id]
        matches = (row["review_status"] == fact.review_status
                   and pd.Timestamp(row["available_at"]) >= pd.Timestamp(fact.available_at))
        for column in ("source_document_id", "source_id", "effective_from", "effective_to"):
            if column in row and column in fact:
                matches = matches and _same_optional(row[column], fact[column])
        if "source_revision_id" in row and "revision_id" in fact:
            matches = matches and _same_optional(row["source_revision_id"], fact.revision_id)
        payload = row.get("record_json", row.get("value_json"))
        if payload is not None and "record_json" in fact:
            matches = matches and _same_record(payload, fact.record_json)
        keep.append(bool(matches))
    return frame.loc[keep].copy()


def load_news_database(root, *, include_candidates=False, decision_at=None, verify_evidence=False):
    """Latest approved facts/proofs, gated by both source and derived knowledge.

    Partial exports without a facts table use conservative equal-clock review
    ordering. With facts present, their history is authoritative; unknown fact
    references are refused. No data, manifest or publication pointer is written.
    """
    root = Path(root).resolve()
    if (root / "database.json").exists():
        pointer = json.loads((root / "database.json").read_bytes())
        selected = (root / pointer["snapshot"]).resolve()
        if not selected.is_relative_to(root) or digest_file(selected / "manifest.json") != pointer["manifest_sha256"]:
            raise ValueError("Changed or escaping news database pointer")
        root = selected
    if verify_evidence:
        verify_files(root)
    entries = json.loads((root / "manifest.json").read_bytes())
    registered = {row["path"]: row for row in entries}
    if len(registered) != len(entries):
        raise ValueError("Duplicate registered news artifact")
    cutoff = pd.Timestamp(decision_at) if decision_at is not None else pd.Timestamp.now(tz="UTC")
    if cutoff.tz is None:
        raise ValueError("News decision requires an aware timestamp")

    def read(name):
        relative = name + ".parquet"
        table = (root / relative).resolve()
        if not table.is_relative_to(root) or digest_file(table) != registered[relative]["sha256"]:
            raise ValueError("Changed registered news table")
        return pd.read_parquet(table).reset_index(drop=True)

    # Retain rejection/unreviewed versions until projections have been resolved.
    history = read("facts") if "facts.parquet" in registered else None
    latest_facts = _latest(_visible(history, cutoff), ["fact_id"]) if history is not None else None
    all_fact_ids = set(history.fact_id) if history is not None else set()
    result = {}
    names = (*_TABLES, *_CANDIDATE_TABLES) if include_candidates else _TABLES
    for name in names:
        if name + ".parquet" not in registered:
            continue
        frame = latest_facts.copy() if name == "facts" else _visible(read(name), cutoff)
        if "review_status" in frame and name not in ("candidate_review", "candidates"):
            if "fact_id" in frame:
                if name != "facts" and latest_facts is not None:
                    frame = _project_versions(frame, latest_facts, all_fact_ids)
                keys = ["fact_id", "edge_id"] if name == "graph_edges" else ["fact_id"]
                frame = _latest(frame, keys)
            frame = frame.loc[frame.review_status.eq("approved")]
        if "active" in frame:
            frame = frame.loc[frame.active]
        result[name] = frame.reset_index(drop=True)
    if "articles" in result:
        ids = set(result["articles"].article_id)
        for name in ("article_entity_links", "article_ticker_links"):
            if name in result:
                result[name] = result[name].loc[result[name].article_id.isin(ids)].reset_index(drop=True)
    if "events" in result and "event_entity_links" in result:
        versions = set(result["events"].event_version_id)
        result["event_entity_links"] = result["event_entity_links"].loc[
            result["event_entity_links"].event_version_id.isin(versions)].reset_index(drop=True)
    if include_candidates and "candidates" in result:
        ids = set(result["candidates"].candidate_id)
        for name in ("candidate_review", "candidate_sources"):
            if name in result:
                result[name] = result[name].loc[result[name].candidate_id.isin(ids)].reset_index(drop=True)
        if result["candidates"].feature_eligible.any():
            raise ValueError("Unreviewed AI candidates cannot become feature-eligible rows")
    return result
