"""Read/deduplicate an AI report into a quarantined research inventory, not PFE facts."""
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

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT = _REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
from trading_system.data.news_research import (
    FIELDS, parse_research, deduplicate, summary, identity, plain, source_urls, evidence_text,
)

INSTRUMENTS = ROOT / "data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v6/instruments.parquet"
ARCHIVE = ROOT / "data/derived/pfe-news/20251014-20261014-reviewed-v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_archive():
    import pandas as pd
    index = defaultdict(list)
    if not (ARCHIVE / "manifest.json").exists():
        return index
    registered = {r["path"]: r for r in json.loads((ARCHIVE / "manifest.json").read_bytes())}
    path = ARCHIVE / "articles.parquet"
    if sha(path) != registered["articles.parquet"]["sha256"]:
        raise ValueError("Changed original archived articles")
    for article in pd.read_parquet(path).to_dict("records"):
        for url in source_urls(article["url"]):
            index[url].append(article)
    return index


def feature_routes(row):
    kind = plain(row["fields"]["event_type"])
    routes = ["D:event_activity_status_recency"]
    if kind in ("earnings", "guidance_revision"):
        routes.append("C:financial_statement_candidate_needs_metric_period_scale_basis")
    if kind in ("other", "acquisition", "supply_disruption", "product_launch"):
        routes.append("A:relationship_candidate_needs_explicit_type_direction_evidence")
    if kind == "macro_release":
        routes.append("shared_macro_not_per_ticker_news_count")
    return routes


def metric_hints(row):
    if plain(row["fields"]["event_type"]) not in ("earnings", "guidance_revision"):
        return []
    text = " ".join(row["fields"][name] for name in ("affected_products", "magnitude_unit"))
    patterns = dict(revenue=r"\b(revenue|sales)\b", EPS=r"\b(EPS|earnings per share)\b",
        operating_margin=r"operating margin", gross_margin=r"gross margin", capex=r"\b(capex|capital expenditures?)\b",
        free_cash_flow=r"\b(free cash flow|FCF)\b")
    return [name for name, pattern in patterns.items() if re.search(pattern, text, re.I)]


def cleaned_markdown(candidates, by_url, recipe):
    """Mechanical compact view; raw rows/extra fields remain in occurrences."""
    def cell(value):
        return html.escape(plain(str(value))).replace("|", "\\|")
    sources = {url: "S" + str(i).zfill(4) for i, url in enumerate(sorted(by_url), 1)}
    lines = ["# Recherche news — candidats dédoublonnés", "",
        "Vue mécanique du rapport IA, NON base de faits validés. Dates et montants sont des affirmations à vérifier.",
        "Hypothèses économiques et rappels méthodologiques répétitifs omis de cette vue, pas des exports complets.",
        str(len(candidates)) + " candidats, pas un nombre garanti d'événements économiques distincts.",
        "Rapport brut SHA-256 : `" + recipe["input_sha256"] + "`.",
        "Provenance, champs complets et occurrences : candidates.csv / occurrences.parquet dans ce dossier.", ""]
    current = None
    for row in sorted(candidates, key=lambda r: (r["tickers"][0] if r["tickers"] else "?", r["source_line"])):
        ticker = row["tickers"][0] if row["tickers"] else "?"
        if ticker != current:
            lines += ["", "## " + ticker, "", "| ID | Tickers | Type / statut | Publication déclarée | Entités / produit | Magnitude déclarée | Citation déclarée | Sources |",
                "|---|---|---|---|---|---|---|---|"]
            current = ticker
        f = row["fields"]
        values = [row["candidate_id"].split(":")[1][:10], ", ".join(row["tickers"]),
            f["event_type"] + " / " + f["event_status"], f["first_known_publication_time"],
            f["entities_involved"] + " / " + f["affected_products"], f["event_magnitude"] + " / " + f["magnitude_unit"],
            f["evidence_quote"]]
        references = " ".join("[" + sources[u] + "][" + sources[u] + "]" for u in row["urls"]) or "URL manquante"
        lines.append("| " + " | ".join(cell(v) for v in values) + " | " + references + " |")
    lines += ["", "## Catalogue des liens candidats", ""]
    lines += ["[" + code + "]: " + url for url, code in sources.items()]
    return "\n".join(lines) + "\n"


def run(args):
    import pandas as pd
    path = args.input.resolve()
    text = path.read_text(encoding="utf-8-sig")
    occurrences, unparsed, sections = parse_research(text)
    candidates = deduplicate(occurrences)
    archive = read_archive()
    instruments = pd.read_parquet(INSTRUMENTS)
    universe = instruments.loc[instruments.hourly_available, ["ticker", "issuer_id"]].drop_duplicates()
    recipe = dict(schema_version=1, input_path=str(path), input_sha256=sha(path),
        instruments_sha256=sha(INSTRUMENTS), archive_manifest_sha256=sha(ARCHIVE / "manifest.json") if archive else None,
        code_sha256=sealed_code([Path(__file__), ROOT / "src/trading_system/data/news_research.py"], style="relative"))
    output = (args.output or ROOT / "artifacts/research/news-research" / identity(recipe)[:12]).resolve()
    if not output.is_relative_to(ROOT / "artifacts/research/news-research"):
        raise ValueError("Research outputs must stay below artifacts/research/news-research")
    if (output / "manifest.json").exists():
        if json.loads((output / "recipe.json").read_bytes()) != recipe:
            raise ValueError("Changed research recipe; choose a new destination")
        for record in json.loads((output / "manifest.json").read_bytes()):
            target = (output / record["path"]).resolve()
            if not target.is_relative_to(output) or sha(target) != record["sha256"]:
                raise ValueError("Changed research output")
        return json.loads((output / "report.json").read_bytes())
    if output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty research output without final manifest")
    output.mkdir(parents=True, exist_ok=True)
    flattened = []
    for row in candidates:
        originals = {doc["source_document_id"]: doc for url in row["urls"] for doc in archive.get(url, [])}
        quote = evidence_text(row["fields"]["evidence_quote"])
        exact = [doc for doc in originals.values() if quote and quote in doc["text"]]
        days = {doc["published_date"] for doc in originals.values()}
        row["existing_archived_document_ids"] = sorted(originals)
        row["archived_quote_exact"] = bool(exact)
        row["archived_publication_day_conflict"] = bool(days and row["publication_day_candidate"] and row["publication_day_candidate"] not in days)
        row["feature_routes"] = feature_routes(row)
        row["metric_hints"] = metric_hints(row)
        flattened.append({k: v for k, v in row.items() if k not in ("fields", "extra_fields")})
        flattened[-1].update({"reported_" + k: v for k, v in row["fields"].items()})
        flattened[-1]["extra_fields_json"] = json.dumps(row["extra_fields"], ensure_ascii=False)
    by_url = defaultdict(list)
    for row in candidates:
        for url in row["urls"]:
            by_url[url].append(row)
    sources = []
    for url, rows in sorted(by_url.items()):
        days = sorted({r["publication_day_candidate"] for r in rows if r["publication_day_candidate"]})
        sources.append(dict(url=url, host=urlsplit(url).hostname,
            candidate_ids=[r["candidate_id"] for r in rows], tickers=sorted({t for r in rows for t in r["tickers"]}),
            claimed_publication_days=days, candidate_count=len(rows),
            existing_archived_document=bool(archive.get(url)), source_not_yet_captured=not bool(archive.get(url)),
            multiple_claimed_days_require_version_review=len(days) > 1,
            pdf_candidate=urlsplit(url).path.lower().endswith(".pdf"), verification_status="unreviewed_ai_report"))
    clusters = defaultdict(list)
    for row in candidates:
        clusters[row["possible_claim_cluster_id"]].append(row)
    variants = [dict(possible_claim_cluster_id=key, candidate_ids=[r["candidate_id"] for r in rows],
        differing_fields=[f for f in FIELDS if len({plain(r["fields"][f]) for r in rows}) > 1],
        tickers=sorted({t for r in rows for t in r["tickers"]}),
        warning="Possible variants, not automatically a single economic event")
        for key, rows in clusters.items() if len(rows) > 1]
    ticker_rows = []
    issuer_for = universe.set_index("ticker").issuer_id.to_dict()
    for instrument in universe.itertuples():
        aliases = set(universe.loc[universe.issuer_id.eq(instrument.issuer_id), "ticker"])
        direct = [r for r in candidates if instrument.ticker in r["tickers"]]
        related = [r for r in candidates if aliases.intersection(r["tickers"])]
        ticker_rows.append(dict(ticker=instrument.ticker, issuer_id=instrument.issuer_id,
            direct_candidates=len(direct), issuer_candidates=len(related),
            inherited_from_other_share_class=bool(not direct and related),
            source_urls=len({u for r in related for u in r["urls"]}),
            claimed_zoned_clocks=sum(r["publication_precision_candidate"] == "claimed_zoned_clock" for r in related),
            date_only=sum(r["publication_precision_candidate"] == "day" for r in related),
            publication_day_outside_pilot=sum("publication_day_outside_hourly_pilot" in r["flags"] for r in related),
            coverage_status="unknown", no_news_claim=False))
    report = summary(occurrences, candidates, sections, unparsed)
    report.update(input_bytes=path.stat().st_size, input_lines=len(text.splitlines()), input_sha256=sha(path),
        output_dir=str(output.relative_to(ROOT)), created_at=datetime.now(timezone.utc).isoformat(),
        traded_tickers=len(universe), issuers=universe.issuer_id.nunique(),
        covered_ticker_sections=len({t for r in candidates for t in r["tickers"]}),
        tickers_with_issuer_candidates=sum(r["issuer_candidates"] > 0 for r in ticker_rows),
        missing_direct_ticker_sections=sorted(set(issuer_for) - {s["ticker"] for s in sections}),
        existing_archive_urls=sum(row["existing_archived_document"] for row in sources),
        candidates_linked_to_existing_archive=sum(bool(row["existing_archived_document_ids"]) for row in candidates),
        candidates_with_exact_quote_in_existing_archive=sum(row["archived_quote_exact"] for row in candidates),
        archived_publication_day_conflicts=sum(row["archived_publication_day_conflict"] for row in candidates),
        source_code_routes_resolved=sum(r["source_resolution"] == "unambiguous_same_section_source_code" for r in occurrences),
        financial_metric_hint_counts=dict(Counter(m for r in candidates for m in r["metric_hints"])),
        shared_sources_with_multiple_claimed_days=sum(s["multiple_claimed_days_require_version_review"] for s in sources),
        network_requests=0, production_database_modified=False, raw_report_modified=False)
    tables = dict(candidates=pd.DataFrame(flattened), occurrences=pd.DataFrame([
        {**{k: v for k, v in r.items() if k not in ("fields", "extra_fields")},
         "fields_json": json.dumps(r["fields"], ensure_ascii=False),
         "extra_fields_json": json.dumps(r["extra_fields"], ensure_ascii=False)} for r in occurrences]),
        sources=pd.DataFrame(sources), ticker_inventory=pd.DataFrame(ticker_rows),
        possible_variants=pd.DataFrame(variants), parse_quarantine=pd.DataFrame(unparsed))
    files = []
    for name, frame in tables.items():
        target = output / (name + ".parquet")
        frame.to_parquet(target, index=False)
        files.append(dict(path=target.name, sha256=sha(target), rows=len(frame)))
        if name in ("candidates", "sources", "ticker_inventory"):
            view = frame.copy()
            for column in view:
                if view[column].map(lambda v: isinstance(v, (list, dict))).any():
                    view[column] = view[column].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
            target = output / (name + ".csv")
            view.to_csv(target, index=False, encoding="utf-8-sig")
            files.append(dict(path=target.name, sha256=sha(target), rows=len(frame)))
    target = output / "cleaned.md"
    target.write_text(cleaned_markdown(candidates, by_url, recipe), encoding="utf-8")
    files.append(dict(path=target.name, sha256=sha(target)))
    report["cleaned_markdown_bytes"] = target.stat().st_size
    for name, content in (("report.json", report), ("recipe.json", recipe), ("sections.json", sections)):
        target = output / name
        target.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
        files.append(dict(path=name, sha256=sha(target)))
    (output / "manifest.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "docs/news-research.md")
    parser.add_argument("--output", type=Path)
    print(json.dumps(run(parser.parse_args()), indent=2))
