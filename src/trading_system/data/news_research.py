"""Loss-aware triage of AI-authored news tables; never promotes them to facts."""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

FIELDS = (
    "event_type", "entities_involved", "affected_countries", "affected_industries",
    "affected_products", "event_status", "event_magnitude", "magnitude_unit",
    "expected_economic_mechanism", "first_known_publication_time", "evidence_quote", "source_document_id",
)
EVENT_TYPES = frozenset(("earnings", "guidance_revision", "regulation", "export_restriction",
    "supply_disruption", "acquisition", "product_launch", "litigation", "management_change", "macro_release", "other"))
TRACKING = frozenset(("trk", "fbclid", "gclid", "mc_cid", "mc_eid"))


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def plain(value):
    value = html.unescape(re.sub(r"\\([_#$*|.\-:])", r"\1", value))
    value = value.replace("**", "").replace("`", "")
    return " ".join(unicodedata.normalize("NFC", value).split()).strip()


def table_cells(line):
    # Some AI rows forgot to escape pipes inside link labels. They cannot be
    # columns: retain the complete bracketed source label instead of shifting fields.
    text = line.strip().strip("|")
    cells, current, brackets, escaped = [], [], 0, False
    for char in text:
        if escaped:
            current.append(char); escaped = False; continue
        if char == "\\":
            current.append(char); escaped = True; continue
        if char == "[": brackets += 1
        elif char == "]": brackets = max(0, brackets - 1)
        if char == "|" and not brackets:
            cells.append("".join(current).strip()); current = []
        else: current.append(char)
    cells.append("".join(current).strip())
    return cells


def field_name(cell):
    value = plain(cell).lower().replace(" ", "_")
    value = re.sub(r"_?\((?:et|utc)\)$", "", value)
    if value in ("event_/_event_type", "event/event_type"):
        return "event_type"
    return value


def source_urls(value):
    """Remove only tracking parameters, preserving semantic query IDs and hosts."""
    urls = set()
    for raw in re.findall(r"https?://[^\s<>\])]+", html.unescape(value)):
        parts = urlsplit(raw)
        if not parts.hostname or parts.username or parts.password:
            continue
        pairs = [(key, val) for key, val in parse_qsl(parts.query, keep_blank_values=True)
                 if not key.lower().startswith("utm_") and key.lower() not in TRACKING]
        urls.add(urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", urlencode(pairs), "")))
    return sorted(urls)


def ticker_heading(line):
    if not re.match(r"^#{1,2}\s", line) or not re.search(r"financial", line, re.I):
        return None
    match = (re.search(r"(?:NYSE|NASDAQ)\s*:\s*([A-Z][A-Z0-9.-]*)", line)
             or re.match(r"^#{1,2}\s+([A-Z][A-Z0-9.-]*)(?=\s|:|\()", line)
             or re.search(r"\(([A-Z][A-Z0-9.-]*)\)", line))
    return match[1] if match else None


def publication_candidate(value, header=""):
    """Profile claimed precision without asserting that the primary source agrees."""
    value = plain(value)
    days = sorted(set(re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", value)))
    if len(days) != 1:
        return None, "multiple_dates" if days else "unknown"
    day = days[0]
    from datetime import date
    try:
        date.fromisoformat(day)
    except ValueError:
        return None, "invalid_date"
    if not re.search(r"(?<!\d)\d{1,2}:\d{2}", value):
        return day, "day"
    explicit = re.search(r"(?:Z\b|[+-]\d{2}:\d{2}|\b(?:UTC|GMT|ET|EST|EDT)\b)", value)
    if explicit or re.search(r"\b[A-Z][A-Za-z_]+/[A-Za-z_]+\b", value) or re.search(r"\((?:ET|UTC)\)", header, re.I):
        return day, "claimed_zoned_clock"
    return day, "unqualified_clock"


def evidence_text(value):
    return plain(value).strip('"“”‘’')


def row_flags(fields, urls, day, precision):
    flags = []
    if not urls:
        flags.append("missing_source_url")
    if day is None:
        flags.append("publication_" + precision)
    elif not "2025-10-14" <= day < "2026-10-14":
        flags.append("publication_day_outside_hourly_pilot")
    if precision == "day":
        flags.append("day_only_not_intraday_ready")
    elif precision == "unqualified_clock":
        flags.append("timezone_unqualified")
    quote = evidence_text(fields["evidence_quote"])
    if quote.lower() in ("", "null", "n/a", "none"):
        flags.append("missing_evidence")
    if "..." in quote or "…" in quote:
        flags.append("ellipsis_not_exact_excerpt")
    if len(quote.split()) > 25:
        flags.append("long_quote_requires_shorter_evidence")
    magnitude = plain(fields["event_magnitude"])
    if magnitude.lower() not in ("", "null", "n/a", "none", "unknown"):
        if not re.fullmatch(r"[+-]?(?:\d[\d,]*\.?\d*|\.\d+)", magnitude):
            flags.append("magnitude_not_single_number")
        else:
            numbers = {float(n.replace(",", "")) for n in re.findall(r"(?<!\w)[+-]?(?:\d[\d,]*\.?\d*|\.\d+)", quote)}
            if float(magnitude.replace(",", "")) not in numbers:
                flags.append("raw_magnitude_not_literal_in_quote")
    if plain(fields["expected_economic_mechanism"]).lower() not in ("", "null", "n/a"):
        flags.append("mechanism_is_report_hypothesis")
    if plain(fields["event_status"]) not in ("confirmed", "announced_plan", "rumor"):
        flags.append("invalid_event_status")
    return flags


def parse_research(text):
    occurrences, unparsed, sections = [], [], []
    ticker, header, original_header, section_line = None, None, None, None
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        found = ticker_heading(line)
        if found:
            ticker, header = found, None
            section_line = number
            sections.append(dict(ticker=ticker, line=number, title=line))
        if not line.strip().startswith("|"):
            continue
        cells = table_cells(line)
        names = [field_name(cell) for cell in cells]
        if set(FIELDS).issubset(names):
            header, original_header = names, cells
            continue
        if number < len(lines) and lines[number].strip().startswith("|"):
            next_cells = table_cells(lines[number])
            if next_cells and all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in next_cells):
                header = None
                continue
        # Every other Markdown table header terminates the current event table.
        if all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells):
            continue
        if not header:
            continue
        if len(cells) != len(header):
            unparsed.append(dict(line=number, ticker=ticker, reason="event_table_width_mismatch", raw=line))
            continue
        fields = {key: cells[header.index(key)] for key in FIELDS}
        event_type = plain(fields["event_type"])
        event_label = event_type
        if event_type not in EVENT_TYPES:
            embedded = [kind for kind in EVENT_TYPES if re.search(r"(?<!\w)" + kind + r"(?!\w)", event_type)]
            if len(embedded) == 1:
                event_type = fields["event_type"] = embedded[0]
        if event_type not in EVENT_TYPES:
            # Retain any apparent event row, but don't interpret prose/QA tables as events.
            if event_type in ("event_type", "Event type"):
                continue
            unparsed.append(dict(line=number, ticker=ticker, reason="unknown_event_type_or_non_event_table", raw=line))
            header = None
            continue
        urls = source_urls(fields["source_document_id"])
        day, precision = publication_candidate(fields["first_known_publication_time"],
            original_header[header.index("first_known_publication_time")])
        normalized = {key: plain(value) for key, value in fields.items()}
        normalized["source_document_id"] = urls or normalized["source_document_id"]
        candidate_id = "claim:" + identity(normalized)[:24]
        quote = evidence_text(fields["evidence_quote"])
        cluster = [urls, event_type, quote] if urls and quote else [candidate_id]
        occurrences.append(dict(candidate_id=candidate_id, possible_claim_cluster_id="cluster:" + identity(cluster)[:24],
            ticker=ticker, section_line=section_line, source_line=number, source_row_sha256=hashlib.sha256(line.encode()).hexdigest(),
            reported_event_label=event_label,
            extra_fields={original_header[i]: value for i, value in enumerate(cells) if header[i] not in FIELDS},
            fields=fields, urls=urls, publication_day_candidate=day, publication_precision_candidate=precision,
            flags=row_flags(fields, urls, day, precision), verification_status="unreviewed_ai_report"))
    # Shorthand source IDs are local to one company response, never a global
    # crosswalk (S01 in two reports can denote two unrelated documents).
    codes = {}
    for row in occurrences:
        match = re.match(r"^\[?([A-Za-z][A-Za-z0-9_:.-]*)\b", plain(row["fields"]["source_document_id"]))
        if match and row["urls"]:
            codes.setdefault((row["section_line"], match[1]), set()).update(row["urls"])
    for row in occurrences:
        row["source_resolution"] = "inline_url"
        code = plain(row["fields"]["source_document_id"]).strip("[]")
        if not row["urls"]:
            found = codes.get((row["section_line"], code), set())
            if len(found) == 1:
                row["urls"] = sorted(found)
                row["source_resolution"] = "unambiguous_same_section_source_code"
            else:
                row["source_resolution"] = "missing_or_ambiguous_source"
        normalized = {key: plain(value) for key, value in row["fields"].items()}
        normalized["source_document_id"] = row["urls"] or normalized["source_document_id"]
        row["candidate_id"] = "claim:" + identity(normalized)[:24]
        quote = evidence_text(row["fields"]["evidence_quote"])
        cluster = [row["urls"], normalized["event_type"], quote] if row["urls"] and quote else [row["candidate_id"]]
        row["possible_claim_cluster_id"] = "cluster:" + identity(cluster)[:24]
        row["flags"] = row_flags(row["fields"], row["urls"], row["publication_day_candidate"], row["publication_precision_candidate"])
    return occurrences, unparsed, sections


def deduplicate(occurrences):
    grouped = {}
    for row in occurrences:
        key = row["candidate_id"]
        if key not in grouped:
            grouped[key] = {**row, "tickers": set(), "source_lines": [], "occurrences": 0}
        entry = grouped[key]
        if row["ticker"]:
            entry["tickers"].add(row["ticker"])
        entry["source_lines"].append(row["source_line"])
        entry["occurrences"] += 1
    rows = []
    for entry in grouped.values():
        entry["tickers"] = sorted(entry["tickers"])
        rows.append(entry)
    return rows


def summary(occurrences, candidates, sections, unparsed):
    section_counts = Counter(row["ticker"] for row in sections)
    clusters = {}
    for row in candidates:
        clusters.setdefault(row["possible_claim_cluster_id"], []).append(row)
    return dict(parsed_event_rows=len(occurrences), deduplicated_candidates=len(candidates),
        exact_repetitions_removed=len(occurrences) - len(candidates), ticker_sections=len(sections),
        unique_ticker_sections=len(section_counts), repeated_sections={t: n for t, n in section_counts.items() if n > 1},
        parse_quarantine=len(unparsed), source_urls=len({u for r in candidates for u in r["urls"]}),
        event_type_counts=dict(Counter(plain(r["fields"]["event_type"]) for r in candidates)),
        status_counts=dict(Counter(plain(r["fields"]["event_status"]) for r in candidates)),
        publication_precision_counts=dict(Counter(r["publication_precision_candidate"] for r in candidates)),
        flags=dict(Counter(flag for row in candidates for flag in row["flags"])),
        possible_variant_clusters=sum(len(rows) > 1 for rows in clusters.values()),
        publication_conflict_clusters=sum(len({r["publication_day_candidate"] for r in rows}) > 1 for rows in clusters.values()),
        all_candidates_unreviewed=True, historical_pit_certified=False,
        definition="A deduplicated candidate is not a distinct verified economic event")
