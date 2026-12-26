"""Unit tests verifying the shared domain demand, payoff math, and urban road network."""

import numpy as np
import pytest
from ridegt.domain.models import FleetConfig, MarketParameters, ZoneConfig, RoadLink
from ridegt.domain.demand import (
    compute_logit_shares,
    compute_zone_demand,
    compute_allocated_quantities,
    compute_fleet_payoffs,
    evaluate_market_round,
    generate_bimatrix_game,
)
from ridegt.domain.network import UrbanRoadNetwork


def test_logit_shares_sum_to_one():
    fares = np.array([15.0, 20.0, 25.0])
    qualities = np.array([0.0, 0.0, 0.0])
    shares = compute_logit_shares(fares, qualities, lambda_sensitivity=0.2, reference_fare=20.0)
    assert np.isclose(np.sum(shares), 1.0)
    # Lower fare should get higher market share
    assert shares[0] > shares[1] > shares[2]


def test_quality_shift_increases_share():
    fares = np.array([20.0, 20.0])
    # Equal fares, but fleet 0 pays a driver bonus (theta=0.5)
    qualities = np.array([0.5, 0.0])
    shares = compute_logit_shares(fares, qualities, lambda_sensitivity=0.2, reference_fare=20.0)
    assert shares[0] > shares[1]
    assert np.isclose(np.sum(shares), 1.0)


def test_zone_demand_elasticity():
    base_d = 1000.0
    ref_p = 20.0
    beta = 0.5
    # When price equals reference fare, demand is base_demand
    d_norm = compute_zone_demand(base_d, average_fare=20.0, reference_fare=ref_p, market_elasticity=beta)
    assert np.isclose(d_norm, 1000.0)

    # When price is higher, demand shrinks
    d_high = compute_zone_demand(base_d, average_fare=25.0, reference_fare=ref_p, market_elasticity=beta)
    assert d_high < 1000.0
    assert np.isclose(d_high, 1000.0 * (1.0 - 0.5 * (5.0 / 20.0)))


def test_capacity_and_spillover():
    nominal = np.array([600.0, 400.0])
    capacities = np.array([500.0, 600.0])  # Fleet 0 is constrained at 500, has 100 unserved
    spillover = 0.5
    q = compute_allocated_quantities(nominal, capacities, spillover)
    # Fleet 0 capped at 500
    assert q[0] == 500.0
    # Fleet 1 absorbs 50% of the 100 unserved riders
    assert q[1] == 400.0 + 0.5 * 100.0


def test_bimatrix_generator():
    fleet_a = FleetConfig(name="Fleet A", capacity=1000.0, cost_per_ride=8.0)
    fleet_b = FleetConfig(name="Fleet B", capacity=1000.0, cost_per_ride=8.0)
    zones = {
        "Downtown": ZoneConfig(name="Downtown", base_demand=1500.0),
        "Airport": ZoneConfig(name="Airport", base_demand=1000.0),
    }
    actions_a = [("Downtown", 18.0), ("Airport", 22.0)]
    actions_b = [("Downtown", 18.0), ("Airport", 22.0)]
    params = MarketParameters()

    ua, ub = generate_bimatrix_game(fleet_a, fleet_b, actions_a, actions_b, zones, params)
    assert ua.shape == (2, 2)
    assert ub.shape == (2, 2)
    # Diagonal when both in Downtown has equal payoffs by symmetry
    assert np.isclose(ua[0, 0], ub[0, 0])


def test_urban_road_network_topology():
    net = UrbanRoadNetwork()
    assert net.num_links == 12
    # Exactly 10 non-cyclic paths from Airport (O) to Downtown (D)
    assert net.num_paths == 10
    assert net.delta.shape == (12, 10)

    # Path flows sum to total demand
    total_flow = 3000.0
    path_flows = np.ones(net.num_paths) * (total_flow / net.num_paths)
    link_flows = net.link_flows_from_path_flows(path_flows)
    assert len(link_flows) == 12
    # Flow leaving origin node O (links 0, 1, 10) must equal total_flow
    assert np.isclose(link_flows[0] + link_flows[1] + link_flows[10], total_flow)
