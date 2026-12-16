"""Conservative publication qualification of captured pages, independent of AI rows."""
from datetime import datetime, timedelta, timezone
import re

from .pfe_news import extract_publication


def publication_metadata(body, text, url, review=None):
    meta = extract_publication(body, text, source_url=url)
    notes = []
    fatal = [s for s in meta["publication_issues"] if s != "Conflicting publication times; retain day only"]
    if fatal:
        raise ValueError("; ".join(fatal))
    if meta["publication_issues"]:
        notes.extend(meta["publication_issues"])
    if not meta["published_date"] and review:
        quote = review.get("publication_quote")
        if not quote or quote not in text:
            raise ValueError("Reviewed publication header absent from source text")
        from pfe.extraction.validation import date_in_evidence
        if not date_in_evidence(review["published_date"], quote):
            raise ValueError("Reviewed publication day not supported by its header")
        meta.update(published_date=review["published_date"], published_at=None, publication_precision="day",
            publication_basis="assistant reviewed original publication header; no exact clock")
        notes.append("Explicit source header reviewed; not an AI table timestamp")
    if not meta["published_date"]:
        raise ValueError("Publication day requires primary-source review")
    # Visible issuer publication clocks sometimes disagree with JSON-LD clocks.
    # Never resolve this by arbitrarily selecting one, or by replacing with SEC acceptance.
    pattern = r"([A-Z][a-z]+ \d{1,2}, \d{4})\s+(?:at\s+)?(\d{1,2}):(\d{2})\s*(AM|PM)\s+(EST|EDT|UTC)\b"
    normalized = " ".join(text.split())
    for match in re.finditer(pattern, normalized):
        try:
            stamp = datetime.strptime(match[1], "%B %d, %Y")
        except ValueError:
            continue
        if stamp.date().isoformat() != meta["published_date"]:
            continue
        offset = {"EST": -5, "EDT": -4, "UTC": 0}[match[5]]
        instant = stamp.replace(hour=int(match[2]) % 12 + (12 if match[4] == "PM" else 0), minute=int(match[3]),
            tzinfo=timezone(timedelta(hours=offset))).astimezone(timezone.utc)
        if meta["published_at"] and datetime.fromisoformat(meta["published_at"]) != instant:
            notes.append("Visible source clock disagrees with metadata; preserve day only")
            meta.update(published_at=None, publication_precision="day")
    if not "2025-10-14" <= meta["published_date"] < "2026-10-14":
        raise ValueError("Primary publication outside frozen year")
    if meta["published_at"] and not "2025-10-14" <= meta["published_at"][:10] < "2026-10-14":
        raise ValueError("Primary publication clock outside UTC year")
    title = meta["title"]
    if not title or re.search(r"^(just a moment|access denied|service unavailable|site maintenance|robot check)", title, re.I):
        raise ValueError("Missing/blocked source title")
    meta["qualification_notes"] = notes
    return meta
