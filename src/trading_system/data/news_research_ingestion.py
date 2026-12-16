"""Planning/safety for quarantined research ingestion; no promotion to PFE facts."""
from __future__ import annotations

import hashlib
import ipaddress
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_files(root):
    root = Path(root).resolve()
    for row in json.loads((root / "manifest.json").read_bytes()):
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest_file(path) != row["sha256"]:
            raise ValueError("Changed registered news artifact")


def fetchable_url(url):
    try:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment or parts.port not in (None, 443):
            return False
        host = parts.hostname.lower()
        if "." not in host or host.endswith((".local", ".localhost", ".internal", ".test", ".invalid", ".example")):
            return False
        try:
            ipaddress.ip_address(host)
            return False  # literal addresses are never news publishers
        except ValueError:
            pass
        return not parts.path.lower().endswith((".pdf", ".zip", ".xls", ".xlsx", ".csv", ".json", ".xml"))
    except (ValueError, TypeError):
        return False


def collection_plan(candidates, instruments, *, per_issuer=2, priority_urls=()):
    """Round-robin issuer sources, original-period/declared-type only, never returns."""
    issuers = instruments.loc[instruments.hourly_available, ["ticker", "issuer_id"]]
    mapping = issuers.set_index("ticker").issuer_id.to_dict()
    by_issuer, by_url = {}, {}
    for row in candidates.to_dict("records"):
        day = row["publication_day_candidate"]
        if not day or not "2025-10-14" <= day < "2026-10-14" or row["reported_event_status"] == "rumor":
            continue
        for url in row["urls"]:
            if not fetchable_url(url):
                continue
            item = by_url.setdefault(url, dict(url=url, candidate_ids=set(), issuer_ids=set(), tickers=set(), claimed_days=set()))
            item["candidate_ids"].add(row["candidate_id"])
            item["claimed_days"].add(day)
            item["tickers"].update(row["tickers"])
            item["issuer_ids"].update(mapping[t] for t in row["tickers"] if t in mapping)
            # Prefer explicit earnings/news releases over full filings or press mirrors.
            path = urlsplit(url).path.lower(); host = urlsplit(url).hostname
            rank = (0 if row["reported_event_type"] == "earnings" else 1,
                2 if host == "www.sec.gov" else 1 if any(x in host for x in ("reuters", "nasdaq", "financialcontent", "marketscreener")) else 0,
                0 if re.search(r"earnings|results|reports|quarter|financial", path) else 1, day, url)
            for issuer in item["issuer_ids"]:
                old = by_issuer.setdefault(issuer, {}).get(url)
                if old is None or rank < old:
                    by_issuer[issuer][url] = rank
    selected = []
    for url in priority_urls:
        if url in by_url and url not in selected:
            selected.append(url)
    for round_index in range(per_issuer):
        for issuer in sorted(by_issuer):
            ranked = sorted(by_issuer[issuer], key=by_issuer[issuer].get)
            if round_index < len(ranked) and ranked[round_index] not in selected:
                selected.append(ranked[round_index])
    return [dict(source_id="research:" + hashlib.sha256(url.encode()).hexdigest()[:24],
        **{k: sorted(v) if isinstance(v, set) else v for k, v in by_url[url].items()}) for url in selected]
