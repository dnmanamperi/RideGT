"""Unit tests for Module 1C: Wardrop User Equilibrium, Social Optimum, and Price of Anarchy."""

import numpy as np
import pytest
from ridegt.domain.models import RoadLink
from ridegt.domain.network import UrbanRoadNetwork
from ridegt.solvers.congestion import NetworkCongestionSolver


def test_pigou_network_poa():
    """Verify solver on classic Pigou network with degree-4 BPR latency.

    Pigou's example with polynomial latency:
    Link 1: congestible link t1(x1) = 1 + (x1/c1)^4
    Link 2: constant link t2(x2) = 2.0
    For demand = 1.0, capacity = 1.0:
    User Equilibrium flows solely on Link 1 because t1(1) = 2.0 <= t2 = 2.0.
    Social Optimum shifts flow to reduce total travel time, resulting in PoA > 1.
    """
    pigou = UrbanRoadNetwork()
    pigou.links = [
        RoadLink(id=0, source="O", target="D", free_flow_time=1.0, capacity=1.0, alpha=1.0, beta=4.0),
        RoadLink(id=1, source="O", target="D", free_flow_time=2.0, capacity=1e9, alpha=0.0, beta=4.0),
    ]
    pigou.paths = [[0], [1]]
    pigou.delta = np.eye(2)

    solver = NetworkCongestionSolver(pigou)
    poa_res = solver.compute_price_of_anarchy(demand=1.0)
    assert poa_res.price_of_anarchy >= 1.0
    # For beta=4 polynomial, Roughgarden-Tardos theoretical bound is ~2.15
    assert poa_res.price_of_anarchy <= 2.15
    # Social optimum has strictly lower total travel time than selfish equilibrium
    assert poa_res.so_result.total_travel_time < poa_res.ue_result.total_travel_time


def test_urban_network_wardrop_ue_and_so():
    net = UrbanRoadNetwork()
    solver = NetworkCongestionSolver(net)
    demand = 2000.0

    ue = solver.solve_wardrop_ue(demand)
    so = solver.solve_social_optimum(demand)

    # Social Optimum must have total travel time <= User Equilibrium
    assert so.total_travel_time <= ue.total_travel_time + 1e-4

    # Price of Anarchy must be >= 1.0
    poa = ue.total_travel_time / so.total_travel_time
    assert poa >= 1.0


def test_wardrop_first_principle_equal_used_path_costs():
    """In Wardrop UE, all paths with positive flow must have equal travel times."""
    net = UrbanRoadNetwork()
    solver = NetworkCongestionSolver(net)
    ue = solver.solve_wardrop_ue(demand=2500.0)

    used_paths = np.where(ue.path_flows > 1.0)[0]
    if len(used_paths) > 1:
        used_costs = ue.path_costs[used_paths]
        # Spread across used paths must be small
        assert np.max(used_costs) - np.min(used_costs) < 1.0
