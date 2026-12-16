"""Lossless local taxonomy. A source sector outranks words in an industry name.

This is an internal taxonomy, not a licensed/verified historical GICS mapping.
Raw labels stay intact; normalization does not establish historical availability.
"""
from __future__ import annotations

import re
import unicodedata

MAPPING_VERSION = "sector-hierarchy-v2"
CANONICAL_SECTORS = (
    "energy", "materials", "industrials", "consumer_cyclical", "consumer_defensive",
    "healthcare", "financial_services", "technology", "communication_services",
    "utilities", "real_estate",
)
# Legacy sub-buckets remain selectable, with a proper communications parent.
SECTOR_BUCKETS = ["energy", "banks", "insurance", "materials", "industrials",
    "consumer_defensive", "consumer_cyclical", "healthcare", "technology", "telecom",
    "utilities", "real_estate", "financial_services", "communication_services", "unknown"]
ALIASES = {
    "basic materials": "materials", "materials": "materials", "energy": "energy",
    "industrials": "industrials", "industrial": "industrials",
    "consumer cyclical": "consumer_cyclical", "consumer discretionary": "consumer_cyclical",
    "consumer defensive": "consumer_defensive", "consumer staples": "consumer_defensive",
    "healthcare": "healthcare", "health care": "healthcare",
    "financial services": "financial_services", "financials": "financial_services",
    "technology": "technology", "information technology": "technology",
    "communication services": "communication_services", "telecommunication services": "communication_services",
    "utilities": "utilities", "utility": "utilities", "real estate": "real_estate",
}


def text(value):
    result = str(value).strip() if value is not None else ""
    return "unknown" if result.casefold() in ("", "nan", "none", "null", "<na>") else result


def slug(value):
    normalized = unicodedata.normalize("NFKD", text(value)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", normalized).strip("_") or "unknown"


def _industry_sector(industry):
    key = slug(industry)
    rules = (
        ("utilities", r"(?:^|_)utilit(?:y|ies)(?:_|$)"),
        ("technology", r"semiconductor|software|computer_hardware|consumer_electronics|communication_equipment|information_technology"),
        ("financial_services", r"(?:^|_)banks?(?:_|$)|banque|insurance|assurance|capital_markets|asset_management|credit_services|stock_exchanges"),
        ("real_estate", r"(?:^|_)reit(?:_|$)|real_estate"),
        ("energy", r"oil|gas_e_p|gas_integrated|gas_equipment|gas_midstream|gas_refining"),
        ("healthcare", r"healthcare|medical|pharma|biotech|drug_manufacturers|diagnostics"),
        ("communication_services", r"telecom|entertainment|internet_content"),
        ("materials", r"specialty_chemicals|steel|copper|gold|industrial_gases|building_materials"),
        ("industrials", r"aerospace|railroads|industrial_machinery|conglomerates|logistics|waste_management|construction_machinery"),
    )
    return next((sector for sector, pattern in rules if re.search(pattern, key)), "unknown")


def resolve_classification(sector=None, industry=None, legacy_bucket=None):
    source = text(sector).casefold().replace("_", " ")
    primary = ALIASES.get(source, "unknown")
    inferred = _industry_sector(industry)
    basis = "explicit_source_sector" if primary != "unknown" else "unresolved"
    if primary == "unknown" and inferred != "unknown":
        primary, basis = inferred, "industry_fallback"
    old = slug(legacy_bucket)
    if primary == "unknown" and old in SECTOR_BUCKETS and old != "unknown":
        primary = {"banks": "financial_services", "insurance": "financial_services",
                   "telecom": "communication_services"}.get(old, old)
        basis = "legacy_bucket_only"
    detail = slug(industry)
    subsector = detail
    bucket = primary
    if primary == "financial_services":
        if re.search(r"(?:^|_)banks?(?:_|$)|banque", detail) or (detail == "unknown" and old == "banks"):
            bucket = subsector = "banks"
        elif "insurance" in detail or "assurance" in detail or (detail == "unknown" and old == "insurance"):
            bucket = subsector = "insurance"
    elif primary == "communication_services" and ("telecom" in detail or (detail == "unknown" and old == "telecom")):
        bucket = subsector = "telecom"
    return dict(sector_canonical=primary, industry_canonical=detail, subsector_canonical=subsector,
        sector_bucket=bucket, sector_mapping_basis=basis, sector_mapping_version=MAPPING_VERSION,
        sector_source_conflict=bool(inferred != "unknown" and primary != inferred),
        sector_bucket_corrected=bool(bucket != old))


def normalize_sector_bucket(sector=None, industry=None):
    return resolve_classification(sector, industry)["sector_bucket"]


def canonicalize_frame(frame):
    """Return a copy, preserving raw values and producing repeatable corrections."""
    import pandas as pd
    out = frame.copy()
    for raw, source in (("sector_raw", "sector"), ("industry_raw", "industry"), ("sector_bucket_raw", "sector_bucket")):
        if raw not in out:
            out[raw] = out[source] if source in out else None
    # Resolve only distinct metadata tuples, not each of 782k repeated rows.
    keys = ["sector_raw", "industry_raw", "sector_bucket_raw"]
    normalized = out[keys].map(text)
    distinct = normalized.drop_duplicates()
    lookup = {tuple(row): resolve_classification(*row) for row in distinct.itertuples(index=False, name=None)}
    values = pd.DataFrame([lookup[tuple(row)] for row in normalized.itertuples(index=False, name=None)], index=out.index)
    for column in values:
        out[column] = values[column]
    out.attrs.update(sector_mapping_version=MAPPING_VERSION, classification_point_in_time=False)
    return out
