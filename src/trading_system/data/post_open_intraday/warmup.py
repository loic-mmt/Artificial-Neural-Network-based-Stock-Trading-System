"""Explicit, verified reuse of identical offline PFE computations across recipes."""
from pathlib import Path
import shutil

from trading_system.artifacts.multimodal_study import atomic_write_json,sha256_file
from trading_system.training.pfe_screening import read_json


def import_verified_warmup(root, output, request, source):
    root,output,source = Path(root).resolve(),Path(output).resolve(),Path(source).resolve()
    destination = Path(request["output"]).resolve()
    if destination != output/"warmup" or source == destination:
        raise ValueError("Warmup reuse requires distinct, scoped source and destination")
    old_request_path = source.parent/"support-warmup.json"
    old_request = read_json(old_request_path)
    comparable = lambda value:{k:v for k,v in value.items() if k!="output"}
    if comparable(old_request) != comparable(request):
        raise ValueError("Warmup reuse: different dates, names, checkout or raw sources")
    # Changes to the caller/store do not change these OHLCV calculations.
    # Verify the actual helper and its compute/checkout initialization code.
    origin = read_json(source.parent/"preparation-recipe.json")
    dependencies = ("scripts/training/prepare_post_open_support.py",
                    "scripts/pfe/ohlcv/build_us_hourly_pfe_features.py",
                    "scripts/pfe/ohlcv/download_us_hourly_pfe.py")
    for name in dependencies:
        if origin["code"].get(name) != sha256_file(root/name):
            raise ValueError("Warmup reuse: changed computation dependency " + name)
    runtime = read_json(source/"runtime.json")
    if runtime["helper_sha256"] != sha256_file(root/dependencies[0]):
        raise ValueError("Warmup reuse: changed helper runtime")
    old_request_sha = sha256_file(old_request_path)
    registered = {}
    # Validate everything before copying anything. The normal helper will also
    # compare the isolated runtime and initialize the pinned PFE checkout.
    for ticker,item in request["sources"].items():
        if Path(ticker).name != ticker or ticker in (".",".."):
            raise ValueError("Unsafe warmup ticker")
        marker = read_json(source/(ticker+".json"))
        expected = {"source":item["sha256"],"start":request["start"],"end":request["end"],
                    "names":request["names"],"request_sha256":old_request_sha}
        if marker["identity"] != expected or sha256_file(source/(ticker+".parquet")) != marker["sha256"]:
            raise ValueError("Warmup reuse: changed registered prefix " + ticker)
        if sha256_file(item["path"]) != item["sha256"]:
            raise ValueError("Warmup reuse: changed raw input " + ticker)
        registered[ticker] = marker
    destination.mkdir(parents=True,exist_ok=True)
    new_request_path = output/"support-warmup.json"
    atomic_write_json(new_request_path,request)
    request_sha = sha256_file(new_request_path)
    runtime_path = destination/"runtime.json"
    if runtime_path.exists() and read_json(runtime_path) != runtime:
        raise ValueError("Warmup reuse: existing runtime differs")
    atomic_write_json(runtime_path,runtime)
    for ticker,marker in registered.items():
        target = destination/(ticker+".parquet")
        if target.exists() and sha256_file(target) != marker["sha256"]:
            raise ValueError("Warmup reuse: refusing to replace existing prefix " + ticker)
        if not target.exists():
            shutil.copyfile(source/(ticker+".parquet"),target)
        identity = {**marker["identity"],"request_sha256":request_sha}
        new_marker = {"identity":identity,"sha256":marker["sha256"],
                      "reused_from":{"directory":str(source),"request_sha256":old_request_sha,
                                     "marker_sha256":sha256_file(source/(ticker+".json"))}}
        marker_path = destination/(ticker+".json")
        if marker_path.exists() and read_json(marker_path) != new_marker:
            raise ValueError("Warmup reuse: refusing to replace existing receipt " + ticker)
        atomic_write_json(marker_path,new_marker)
    atomic_write_json(destination/"reuse.json",{"origin":str(source),"origin_request_sha256":old_request_sha,
        "computation_dependencies":{name:sha256_file(root/name) for name in dependencies},
        "prefixes":{ticker:marker["sha256"] for ticker,marker in registered.items()}})
    print(f"Verified PFE warmup reuse: {len(registered)} tickers; zero feature recomputations",flush=True)
