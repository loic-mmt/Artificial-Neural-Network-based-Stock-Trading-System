"""Resume the frozen options collector when LSE omits its export row count.

Never replace a known count, relax checksums, recreate exports or change the
feature recipe. The narrow compatibility adjustment has its own audit record.
"""
from __future__ import annotations

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path

import hashlib
import io
import json
from pathlib import Path

import scripts.pfe.options.run_us_options_pfe as original


def inspect_export(body, info, request, max_bytes):
    """An absent provider count is unknown; a supplied count must match exactly."""
    import pyarrow.parquet as pq

    for field in ("dataset", "symbol", "timeframe", "format"):
        if info.get(field) != request[field]:
            raise ValueError("Export metadata differs from requested archive")
    size = info.get("bytes")
    if type(size) is not int or not 0 < size <= max_bytes or len(body) != size:
        raise ValueError("Archive size differs from bounded export")
    checksum = hashlib.sha256(body).hexdigest()
    if checksum != info.get("sha256"):
        raise ValueError("Archive SHA-256 differs from provider")
    rows = pq.ParquetFile(io.BytesIO(body)).metadata.num_rows
    if "rows" not in info:
        raise ValueError("Export row-count metadata is missing")
    expected = info["rows"]
    if expected is not None and (type(expected) is not int or expected < 0 or expected != rows):
        raise ValueError("Download row count differs from export")
    return rows, checksum


class OptionalRowCountRunner(original.Runner):
    def obtain(self, item):
        try:
            return super().obtain(item)
        except ValueError as error:
            if str(error) != "Download row count differs from export":
                raise
            state = self.jobs[item["ticker"]]
            info = state["last_status"]
            if "rows" not in info or info["rows"] is not None:
                raise
        # The frozen collector already downloaded and SHA-256 checked this file.
        # Independently repeat the checks; no new HTTP request or creation POST.
        path = self.root / "transfers" / (state["job_id"] + ".part")
        body = path.read_bytes()
        rows, checksum = inspect_export(body, info, original.export_payload(item, self.recipe),
                                        self.recipe["max_file_bytes"])
        import pandas as pd
        from scripts.pfe.options.build_us_options_pfe_features import normalize_archive

        normalize_archive(pd.read_parquet(io.BytesIO(body)), item["underlying"],
                          pd.Timestamp(self.recipe["start"]), pd.Timestamp(self.recipe["end_exclusive"]))
        audit = dict(version=1, job_id=state["job_id"], ticker=item["ticker"],
                     recipe_sha256=self.recipe_hash, provider_rows=None, parquet_rows=rows,
                     row_count_source="parquet_footer_not_provider_metadata", archive_sha256=checksum,
                     provider_metadata_sha256=original.digest(info),
                     adapter_sha256=sealed_sha256(Path(__file__)),
                     frozen_collector_sha256=sealed_sha256(Path(original.__file__)),
                     adjustment="Accept null count only; size, SHA-256, schema, symbol, clocks and OHLCV validated")
        audit_path = self.root / "recovery" / (state["job_id"] + ".json")
        if audit_path.exists():
            previous = json.loads(audit_path.read_bytes())
            if {k: v for k, v in previous.items() if k != "validated_at"} != audit:
                raise ValueError("Changed export recovery audit")
        else:
            original.atomic_json(audit_path, dict(audit, validated_at=original.utcnow()))
        collection = self.store.begin("lse", "us_options_annual_h1",
                                      {"request": state["request"], "recipe_sha256": self.recipe_hash})
        if "parquet" not in {p["page_id"] for p in self.store.recover(collection)["pages"]}:
            self.store.write_page(collection, "parquet", body, complete=True, row_count=rows,
                                  metadata={"received_at": original.utcnow(), "job_id": state["job_id"],
                                            "sha256": checksum, "row_count_source": "parquet_footer"})
        if hashlib.sha256(self.store.read_page(collection, "parquet")).hexdigest() != checksum:
            raise ValueError("Recovered archive differs from verified transfer")
        state.update(raw_collection=collection, archive_sha256=checksum, download_bytes=len(body),
                     archive_rows=rows, archive_rows_source="parquet_footer", provider_rows=None,
                     recovery_audit=audit_path.relative_to(self.root).as_posix())
        self.save_job(item["ticker"], state)
        # Retain the transfer: no deletion or mutation of provider metadata.
        print(f"Verified null provider count: {item['ticker']} -> {rows} Parquet rows", flush=True)
        return body, checksum


def main(argv=None):
    # The original entry point retains its frozen recipe checks, quota controls
    # and singleton lock; restore the factory for callers sharing this process.
    factory = original.Runner
    original.Runner = OptionalRowCountRunner
    try:
        return original.main(argv)
    finally:
        original.Runner = factory


if __name__ == "__main__":
    main()
