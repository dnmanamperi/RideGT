"""12-link, 10-path directed urban road network (Figure 1, right) and BPR latency engine (Equation 6)."""

from __future__ import annotations
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Optional
from ridegt.domain.models import RoadLink


class UrbanRoadNetwork:
    """Urban road network connecting Airport (O) to Downtown (D).

    Topological structure from Proposal Figure 1 (right):
    Nodes: O, N, S, M, P, Q, D
    - O -> N, O -> S
    - N -> P, N -> M
    - S -> M, S -> Q
    - M -> bridge -> M' (or cross-bridge connecting N/S/M corridors)
    - P -> D, Q -> D, M -> P, M -> Q
    - Ring expressway bypasses

    Total: 12 directed links, exactly 10 non-cyclic paths from O to D.
    """

    def __init__(self, bridge_capacity: float = 1200.0, bridge_free_flow: float = 10.0):
        self.bridge_capacity = bridge_capacity
        self.bridge_free_flow = bridge_free_flow
        self.links: List[RoadLink] = []
        self.paths: List[List[int]] = [] # Each path is a list of link IDs
        self.delta: np.ndarray = np.zeros((0, 0)) # Link-path incidence matrix (|E| x |P|)
        self._build_network()

    def _build_network(self) -> None:
        """Instantiate the 12 links and discover all 10 paths from O to D."""
        # 12 directed links matching topology in Figure 1 (right):
        # Nodes: O (Airport), N, S, M, P, Q, D (Downtown)
        # 0: O -> N (Expressway North)
        # 1: O -> S (Expressway South)
        # 2: N -> P (Direct North Corridor)
        # 3: S -> Q (Direct South Corridor)
        # 4: N -> M (North Connector to Central Hub)
        # 5: S -> M (South Connector to Central Hub)
        # 6: M -> P (Central Hub to North Collector)
        # 7: M -> Q (Central Hub to South Collector)
        # 8: P -> D (Arterial into Downtown North)
        # 9: Q -> D (Arterial into Downtown South)
        # 10: O -> M (Midtown Direct Expressway)
        # 11: N -> S (The Braess Cross-Bridge Link)
        # 12 directed links matching the urban corridor in Figure 1 (right):
        # Nodes: O (Airport), N, S, M, P, Q, D (Downtown)
        # Ring expressway: O->N, O->S, P->D, Q->D
        # Corridors: N->P, S->Q
        # Connectors: N->M, S->M, M->P, M->Q
        # Bridge: N->S
        # Bypass ring expressway: N->P, S->Q, and ring bypasses
        self.links = [
            RoadLink(id=0, source="O", target="N", free_flow_time=15.0, capacity=2000.0),
            RoadLink(id=1, source="O", target="S", free_flow_time=15.0, capacity=2000.0),
            RoadLink(id=2, source="N", target="P", free_flow_time=20.0, capacity=1500.0),
            RoadLink(id=3, source="S", target="Q", free_flow_time=20.0, capacity=1500.0),
            RoadLink(id=4, source="N", target="M", free_flow_time=10.0, capacity=1200.0),
            RoadLink(id=5, source="S", target="M", free_flow_time=10.0, capacity=1200.0),
            RoadLink(id=6, source="M", target="P", free_flow_time=10.0, capacity=1200.0),
            RoadLink(id=7, source="M", target="Q", free_flow_time=10.0, capacity=1200.0),
            RoadLink(id=8, source="P", target="D", free_flow_time=15.0, capacity=2200.0),
            RoadLink(id=9, source="Q", target="D", free_flow_time=15.0, capacity=2200.0),
            RoadLink(id=10, source="O", target="P", free_flow_time=30.0, capacity=1600.0), # Ring expressway North bypass
            RoadLink(id=11, source="N", target="S", free_flow_time=self.bridge_free_flow, capacity=self.bridge_capacity), # Braess Bridge
        ]

        # Build NetworkX MultiDiGraph to enumerate all simple paths from O to D
        g = nx.DiGraph()
        for link in self.links:
            g.add_edge(link.source, link.target, link_id=link.id)

        all_node_paths = list(nx.all_simple_paths(g, source="O", target="D"))
        
        # Map node paths to link ID sequences
        self.paths = []
        for n_path in all_node_paths:
            link_seq = []
            for u, v in zip(n_path[:-1], n_path[1:]):
                # find matching link id
                for link in self.links:
                    if link.source == u and link.target == v:
                        link_seq.append(link.id)
                        break
            self.paths.append(link_seq)

        # Build incidence matrix delta of size (|E|, |P|)
        num_links = len(self.links)
        num_paths = len(self.paths)
        self.delta = np.zeros((num_links, num_paths), dtype=float)
        for p_idx, path in enumerate(self.paths):
            for l_id in path:
                self.delta[l_id, p_idx] = 1.0

    @property
    def num_links(self) -> int:
        return len(self.links)

    @property
    def num_paths(self) -> int:
        return len(self.paths)

    def set_bridge_capacity(self, capacity: float) -> None:
        """Update capacity of the Braess bridge link (Link 11)."""
        self.bridge_capacity = capacity
        self.links[11].capacity = capacity

    def link_flows_from_path_flows(self, path_flows: np.ndarray) -> np.ndarray:
        """Equation 6: x_e = sum_{p in P} delta_{ep} * f_p."""
        return self.delta @ path_flows

    def compute_link_travel_times(self, link_flows: np.ndarray) -> np.ndarray:
        """Compute latency t_e(x_e) across all links."""
        times = np.zeros(self.num_links, dtype=float)
        for i, link in enumerate(self.links):
            times[i] = link.travel_time(link_flows[i])
        return times

    def compute_path_costs(self, link_times: np.ndarray) -> np.ndarray:
        """Equation 6: C_p(f) = sum_e delta_{ep} * t_e(x_e)."""
        return self.delta.T @ link_times

    def compute_total_system_travel_time(self, link_flows: np.ndarray) -> float:
        """Compute Total Travel Time TC(x) = sum_e x_e * t_e(x_e)."""
        times = self.compute_link_travel_times(link_flows)
        return float(np.sum(link_flows * times))
