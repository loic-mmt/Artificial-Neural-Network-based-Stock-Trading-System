"""Research-only heterogeneous graph with causally aligned foreign node prices.

Node IDs are legal companies, never inherited parent prices. Input history and
identity mappings are not certified PIT. Fitted scaling/selection belongs to TRAIN.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import economic_gnn as eg
from .economic_facts import instant

DEFAULT_COLUMNS = ('returns.simple', 'returns.simple_w5', 'candles.range_relative')
MASK_COLUMNS = ('price_observed', 'price_fresh', 'price_same_hour', 'price_age_hours')


def align_prices(frame, decisions, columns, *, listing_from=None, listing_until=None,
                 max_age_hours=96):
    """Last genuinely closed bar only, bounded carry, no pre-IPO/delist prices.

    Unknown numeric cells remain NaN; masks are separate. An observation exists
    even when one of its indicators is warming up. No same-clock intersection
    of Asian and American sessions and no indefinite forward fill.
    """
    if max_age_hours <= 0 or not np.isfinite(max_age_hours):
        raise ValueError('Finite positive price age limit required')
    clocks = pd.DatetimeIndex(decisions)
    if clocks.tz is None or clocks.hasnans or not clocks.is_monotonic_increasing:
        raise ValueError('Sorted timezone-aware decisions required')
    clocks = clocks.tz_convert('UTC')
    values = pd.DataFrame(np.nan, index=clocks, columns=list(columns), dtype=float)
    masks = pd.DataFrame(0., index=clocks, columns=MASK_COLUMNS)
    masks['price_age_hours'] = np.nan
    if frame is None or not len(frame):
        return values, masks
    if len(set(columns)) != len(columns) or not set(columns).issubset(frame):
        raise ValueError('Unknown/duplicate requested price indicator')
    opened = pd.to_datetime(frame.timestamp, utc=True)
    closed = pd.to_datetime(frame.structural_bar_close, utc=True)
    if closed.duplicated().any() or not closed.is_monotonic_increasing or not closed.eq(opened + pd.Timedelta('1h')).all():
        raise ValueError('Invalid source bar clock')
    if np.isinf(frame[list(columns)].to_numpy(float)).any():
        raise ValueError('Infinite node price feature')
    right = frame[list(columns)].copy()
    right['__source_close'] = closed.to_numpy()
    right['__source_open'] = opened.to_numpy()
    joined = pd.merge_asof(pd.DataFrame({'__decision': clocks}), right,
        left_on='__decision', right_on='__source_close', direction='backward')
    age = (joined.__decision - joined.__source_close).dt.total_seconds()/3600
    observed = joined.__source_close.notna()
    if listing_from is not None and pd.notna(listing_from):
        observed &= joined.__source_open.ge(instant(listing_from)) & joined.__decision.ge(instant(listing_from))
    if listing_until is not None and pd.notna(listing_until):
        observed &= joined.__source_open.lt(instant(listing_until)) & joined.__decision.lt(instant(listing_until))
    fresh = observed & age.le(max_age_hours)
    values.iloc[:, :] = joined[list(columns)].to_numpy(float)
    values.loc[~fresh.to_numpy(), :] = np.nan
    masks['price_observed'] = observed.to_numpy(float)
    masks['price_fresh'] = fresh.to_numpy(float)
    masks['price_same_hour'] = (observed & age.lt(1)).to_numpy(float)
    masks['price_age_hours'] = age.where(observed).to_numpy(float)
    return values, masks


@dataclass(frozen=True)
class PricedGraph:
    graph: eg.GraphInputs
    values: np.ndarray
    observed: np.ndarray
    feature_names: tuple[str, ...]
    price_masks: np.ndarray
    price_mask_names: tuple[str, ...]
    node_metadata: pd.DataFrame
    point_in_time: bool = False


class CounterpartyStore:
    """Verify once and cache a caller-selected subset, not all wide files per step."""
    def __init__(self, directory, *, columns=DEFAULT_COLUMNS, allow_non_pit=False):
        if not allow_non_pit:
            raise ValueError('Current historical prices/identities require allow_non_pit=True')
        self.root = Path(directory).resolve()
        self.columns = tuple(columns)
        if not self.columns or len(self.columns) != len(set(self.columns)):
            raise ValueError('Select a nonempty, unique price feature subset')
        self.facts = pd.read_parquet(eg.registered_path(self.root, 'facts.parquet'))
        self.entities = pd.read_parquet(eg.registered_path(self.root, 'entities.parquet'))
        self.securities = pd.read_parquet(eg.registered_path(self.root, 'securities.parquet')).set_index('entity_id')
        if self.securities.index.duplicated().any():
            raise ValueError('One selected security per company required')
        self.registry = json.loads(eg.registered_path(self.root, 'node_features.json').read_bytes())
        self._cache = {}

    def node_frame(self, identity):
        if identity in self._cache:
            return self._cache[identity]
        row = self.registry.get(identity)
        if row is None:
            return None
        root = Path(row['root']).resolve()
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or eg.file_sha256(path) != row['sha256']:
            raise ValueError('Missing/changed node feature artifact')
        frame = pd.read_parquet(path, columns=['timestamp', 'structural_bar_close', *self.columns])
        if len(frame) != row['rows']:
            raise ValueError('Changed node feature row count')
        self._cache[identity] = frame
        return frame

    def snapshot(self, decision_at, *, policy='publication_proxy', families=None,
                 add_reverse=False, max_age_hours=96):
        graph = eg.graph_inputs(self.facts, self.entities, decision_at, policy=policy,
            allow_non_pit=True, families=families, add_reverse=add_reverse)
        numeric, masks, metadata = [], [], []
        for identity in graph.node_ids:
            security = self.securities.loc[identity].to_dict() if identity in self.securities.index else {}
            value, mask = align_prices(self.node_frame(identity), [graph.decision_at], self.columns,
                listing_from=security.get('listing_from'), listing_until=security.get('listing_until'),
                max_age_hours=max_age_hours)
            numeric.append(value.iloc[0].to_numpy(float)); masks.append(mask.iloc[0].to_numpy(float))
            metadata.append(dict(security, entity_id=identity))
        shape = (len(graph.node_ids), len(self.columns))
        array = np.asarray(numeric, dtype=float).reshape(shape)
        return PricedGraph(graph, array, np.isfinite(array), self.columns,
            np.asarray(masks, dtype=float).reshape(-1, len(MASK_COLUMNS)), MASK_COLUMNS,
            pd.DataFrame(metadata))
