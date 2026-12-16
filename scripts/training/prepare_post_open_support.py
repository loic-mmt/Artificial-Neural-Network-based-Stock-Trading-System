"""Offline PFE-runtime helper: XNYS clock and selected pre-year OHLCV features."""
import argparse
import json
from pathlib import Path
import sys
import platform
import importlib.metadata

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    import pandas as pd
    from trading_system.artifacts.multimodal_study import atomic_write_json, sha256_file
    output = Path(request["output"])
    output.mkdir(parents=True, exist_ok=True)
    if request["stage"] == "schedule":
        import exchange_calendars as xc
        calendar = xc.get_calendar("XNYS", start=request["start"], end=request["end"])
        schedule = calendar.schedule.loc[request["start"]:request["end"]].copy()
        frame = pd.DataFrame({"date": pd.to_datetime(schedule.index, utc=True).normalize(),
            "open_at": pd.to_datetime(schedule["open"].to_numpy(), utc=True),
            "close_at": pd.to_datetime(schedule["close"].to_numpy(), utc=True)})
        frame.to_parquet(output / "schedule.parquet", index=False)
        return
    if request["stage"] != "warmup":
        raise ValueError("Unknown offline support stage")
    from scripts.pfe.ohlcv.download_us_hourly_pfe import initialize
    from scripts.pfe.ohlcv.build_us_hourly_pfe_features import compute
    initialize(Path(request["pfe_checkout"]))
    runtime = {"python":platform.python_version(),"packages":{name:importlib.metadata.version(name)
        for name in ("numpy","pandas","pyarrow","scipy","TA-Lib")},"backend":"cpp",
        "helper_sha256":sha256_file(__file__)}
    runtime_path = output/"runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text(encoding="utf-8"))!=runtime:
        raise ValueError("Changed isolated PFE environment; use a new warmup destination")
    atomic_write_json(runtime_path,runtime)
    start, end = pd.Timestamp(request["start"]), pd.Timestamp(request["end"])
    for ticker, item in request["sources"].items():
        marker = output / (ticker + ".json")
        path = output / (ticker + ".parquet")
        identity = {"source": item["sha256"], "start": request["start"], "end": request["end"],
                    "names": request["names"], "request_sha256": sha256_file(args.request)}
        if marker.exists():
            old = json.loads(marker.read_text(encoding="utf-8"))
            if old["identity"] != identity or sha256_file(path) != old["sha256"]:
                raise ValueError("Changed warmup receipt: " + ticker)
            continue
        source = Path(item["path"])
        if sha256_file(source) != item["sha256"]:
            raise ValueError("Changed raw H1: " + ticker)
        raw = pd.read_parquet(source, filters=[("timestamp", "<", end)])
        raw = raw.set_index("timestamp")[["open", "high", "low", "close", "volume"]].sort_index()
        raw = pd.concat([raw.loc[raw.index < start].tail(512), raw.loc[raw.index >= start]])
        features = compute(raw, "cpp")
        if set(request["names"])-set(features.columns):
            raise ValueError("Warmup PFE columns differ from the frozen annual registry")
        features = features[request["names"]]
        features = features.loc[features.index >= start].copy()
        features.insert(0, "structural_bar_close", features.index + pd.Timedelta(hours=1))
        features.insert(0, "timestamp", features.index)
        features.to_parquet(path, index=False, compression="zstd")
        atomic_write_json(marker, {"identity": identity, "sha256": sha256_file(path)})
        print("PFE warmup " + ticker, flush=True)


if __name__ == "__main__":
    main()
