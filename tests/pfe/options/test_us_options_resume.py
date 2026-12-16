"""The resume adapter must not turn unknown counts into a checksum bypass."""
import hashlib
import io
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+", allow_module_level=True)
sys.path[:0] = [str(ROOT), str(ROOT / ".cache/PFE/src")]
import scripts.pfe.options.resume_us_options_pfe as resume
from scripts.pfe.options.resume_us_options_pfe import inspect_export


@pytest.fixture
def export():
    buffer = io.BytesIO()
    pd.DataFrame({"value": [1., 2., 3.]}).to_parquet(buffer, index=False)
    body = buffer.getvalue()
    request = dict(dataset="options", symbol="O", timeframe="1h", format="parquet")
    info = dict(request, bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), rows=None)
    return body, info, request


def test_null_count_is_measured_not_invented(export):
    body, info, request = export
    assert inspect_export(body, info, request, len(body))[0] == 3
    assert info["rows"] is None


def test_known_correct_count_is_checked(export):
    body, info, request = export
    assert inspect_export(body, dict(info, rows=3), request, len(body))[0] == 3


@pytest.mark.parametrize("bad_count", [0, 2, 4, -1, "3", True])
def test_known_incorrect_or_invalid_count_is_refused(export, bad_count):
    body, info, request = export
    with pytest.raises(ValueError, match="row count"):
        inspect_export(body, dict(info, rows=bad_count), request, len(body))


@pytest.mark.parametrize("change", ["hash", "size", "cap", "symbol", "missing_count"])
def test_other_guards_remain_strict(export, change):
    body, info, request = export
    info = dict(info)
    cap = len(body)
    if change == "hash":
        info["sha256"] = "0" * 64
    elif change == "size":
        info["bytes"] += 1
    elif change == "cap":
        cap -= 1
    elif change == "symbol":
        info["symbol"] = "OTHER"
    else:
        del info["rows"]
    with pytest.raises(ValueError):
        inspect_export(body, info, request, cap)


def test_recovery_keeps_provider_evidence_and_is_idempotent(tmp_path, monkeypatch):
    import json
    from pfe.data.storage import RawStore

    table = pd.DataFrame(dict(ts=[pd.Timestamp("2026-01-02T14:00Z")], underlying=["O"],
                              expiry=["2026-01-09"], opt_type=["C"], strike=[100.],
                              osi=["O:O260109C00100000"], open=[1.], high=[2.],
                              low=[1.], close=[2.], volume=[10.]))
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    body = buffer.getvalue()
    worker = resume.OptionalRowCountRunner.__new__(resume.OptionalRowCountRunner)
    worker.root, worker.recipe_hash = tmp_path, "frozen-recipe"
    worker.recipe = dict(start="2025-10-14T00:00:00+00:00", end_exclusive="2026-10-14T00:00:00+00:00",
                         max_file_bytes=100000)
    item = dict(ticker="O", underlying="O")
    request = resume.original.export_payload(item, worker.recipe)
    info = dict(request, status="ready", rows=None, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    worker.jobs = {"O": dict(job_id="test-job", request=request, last_status=info)}
    worker.store = RawStore(tmp_path / "raw", max_page_bytes=100000)
    transfer = tmp_path / "transfers/test-job.part"
    transfer.parent.mkdir()
    transfer.write_bytes(body)

    def omitted_count(*args):
        raise ValueError("Download row count differs from export")

    monkeypatch.setattr(resume.original.Runner, "obtain", omitted_count)
    assert worker.obtain(item) == (body, info["sha256"])
    audit_path = tmp_path / "recovery/test-job.json"
    first_audit = audit_path.read_bytes()
    assert json.loads(first_audit)["parquet_rows"] == 1
    assert worker.jobs["O"]["last_status"]["rows"] is None
    assert worker.jobs["O"]["archive_rows_source"] == "parquet_footer"
    assert worker.store.read_page(worker.jobs["O"]["raw_collection"], "parquet") == body
    assert worker.obtain(item) == (body, info["sha256"])
    assert audit_path.read_bytes() == first_audit
    assert transfer.read_bytes() == body


def test_adapter_never_handles_a_known_count_mismatch(monkeypatch):
    worker = resume.OptionalRowCountRunner.__new__(resume.OptionalRowCountRunner)
    worker.jobs = {"O": {"last_status": {"rows": 2}}}

    def mismatched_count(*args):
        raise ValueError("Download row count differs from export")

    monkeypatch.setattr(resume.original.Runner, "obtain", mismatched_count)
    with pytest.raises(ValueError, match="row count"):
        worker.obtain(dict(ticker="O"))
