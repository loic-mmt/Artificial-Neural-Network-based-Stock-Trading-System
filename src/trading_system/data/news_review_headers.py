"""Explicitly reviewed numeric publication headers; never infer an ambiguous format."""
from datetime import datetime
import re


def reviewed_numeric_day(review, text):
    if review.get("publication_format") != "%m/%d/%Y":
        raise ValueError("Numeric publication requires an explicitly reviewed source date format")
    quote = review.get("publication_quote", "")
    if not quote or quote not in text:
        raise ValueError("Reviewed numeric header absent from source")
    tokens = re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", quote)
    if len(tokens) != 1:
        raise ValueError("Numeric publication header must contain exactly one date")
    day = datetime.strptime(tokens[0], review["publication_format"]).date().isoformat()
    if day != review["published_date"]:
        raise ValueError("Numeric publication conflicts with reviewed day")
    if not "2025-10-14" <= day < "2026-10-14":
        raise ValueError("Numeric publication outside frozen year")
    return day
