"""Deterministic coverage-first selection; no AI field is promoted as a fact."""
from collections import defaultdict
import hashlib

from .news_research_ingestion import fetchable_url


def remaining_plan(sources, candidates, instruments, coverage, prior):
    previous = {r["url"] for r in prior}
    mapping = instruments.loc[instruments.hourly_available].set_index("ticker").issuer_id.to_dict()
    observed = coverage.set_index("ticker").observed_articles.to_dict()
    by_id = candidates.set_index("candidate_id").to_dict("index")
    queues, excluded = defaultdict(list), []
    for row in sources.to_dict("records"):
        if row["url"] in previous:
            continue
        if not fetchable_url(row["url"]):
            excluded.append(dict(url=row["url"], reason="Requires separate PDF/binary/URL qualification; not attempted"))
            continue
        tickers = sorted(row["tickers"])
        issuers = sorted({mapping[t] for t in tickers if t in mapping})
        if not issuers:
            excluded.append(dict(url=row["url"], reason="No identified traded issuer; manual source routing required"))
            continue
        claims = [by_id[c] for c in row["candidate_ids"] if c in by_id]
        types = {r["reported_event_type"] for r in claims}
        item = dict(source_id="research:" + hashlib.sha256(row["url"].encode()).hexdigest()[:24],
                    url=row["url"], candidate_ids=sorted(row["candidate_ids"]), issuer_ids=issuers,
                    tickers=tickers, claimed_days=sorted(row["claimed_publication_days"]))
        owner = min(tickers, key=lambda t: (observed.get(t, 0), t))
        rank = (0 if types - {"earnings", "other"} else 1 if types - {"earnings"} else 2,
                min(item["claimed_days"], default="9999"), row["url"])
        queues[owner].append((rank, item))
    owners = sorted(queues, key=lambda t: (observed.get(t, 0), t))
    for values in queues.values():
        values.sort(key=lambda r: r[0])
    plan = []
    for number in range(max((len(q) for q in queues.values()), default=0)):
        for owner in owners:
            if number < len(queues[owner]):
                plan.append(queues[owner][number][1])
    return plan, excluded
