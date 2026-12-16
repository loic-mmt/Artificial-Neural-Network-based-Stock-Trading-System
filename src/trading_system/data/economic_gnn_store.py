"""Verify economic evidence once, rebuild GNN topology only at evidence changes."""
from __future__ import annotations

from bisect import bisect_right

import numpy as np
import pandas as pd

from trading_system.data import economic_facts as ef
from trading_system.data import economic_gnn as eg


class EconomicGraphStore:
    """In-memory as-of graph cache for training loops, without per-bar file I/O.

    The default remains strict. Explicit publication replay remains non-PIT.
    Topology and evidence are cached; publication age advances at each query.
    """

    def __init__(self, directory, *, policy="strict", allow_non_pit=False,
                 families=None, add_reverse=False):
        if policy not in ("strict", "publication_proxy"):
            raise ValueError("Choose strict or explicit publication_proxy")
        if policy != "strict" and not allow_non_pit:
            raise ValueError("Non-PIT graph requires allow_non_pit=True")
        self.facts = pd.read_parquet(eg.registered_path(directory, "facts.parquet"))
        self.entities = pd.read_parquet(eg.registered_path(directory, "entities.parquet"))
        self.policy, self.allow_non_pit = policy, allow_non_pit
        self.families = None if families is None else tuple(sorted(set(families)))
        self.add_reverse = add_reverse
        self._cache = {}
        self.state_builds = 0
        publication = eg.publication_clocks(self.facts)
        receipts = pd.to_datetime(self.facts.available_at, utc=True, format="mixed")
        known = publication if policy == "publication_proxy" else receipts
        age_clock = publication.fillna(receipts) if policy == "strict" else publication
        boundaries = set(known.dropna())
        boundaries.update(age_clock.dropna() + pd.Timedelta(days=550, nanoseconds=1))
        for column in ("economic_from", "economic_to", "end_uncertain_from"):
            if column in self.facts:
                boundaries.update(pd.to_datetime(self.facts[column].dropna(), utc=True))
        if policy == "strict":
            boundaries.update(pd.to_datetime(self.entities.available_at, utc=True, format="mixed"))
        self._boundaries = sorted(boundaries)

    def graph(self, decision_at):
        decision = ef.instant(decision_at)
        index = bisect_right(self._boundaries, decision) - 1
        if index not in self._cache:
            boundary = self._boundaries[index] if index >= 0 else decision
            self._cache[index] = eg.graph_inputs(self.facts, self.entities, boundary,
                policy=self.policy, allow_non_pit=self.allow_non_pit,
                families=self.families, add_reverse=self.add_reverse)
            self.state_builds += 1
        cached = self._cache[index]
        attributes = cached.edge_attributes.copy()
        elapsed = (decision - cached.decision_at).total_seconds()/86400
        if len(attributes):
            known = attributes[:, 2] == 1
            attributes[known, 1] = np.maximum(0., attributes[known, 1] + elapsed)
        # Caller mutations must not poison later decisions' cached structure.
        return eg.GraphInputs(cached.node_ids, cached.relation_names, cached.edge_index.copy(),
            cached.edge_type.copy(), attributes, cached.edge_attribute_names,
            cached.evidence.copy(deep=True), self.policy, decision)
