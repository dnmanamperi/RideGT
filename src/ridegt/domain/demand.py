"""Domain equations (1) and (2) for RideGT demand splitting, capacity constraints, and fleet payoffs."""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Tuple, Optional
from ridegt.domain.models import FleetConfig, MarketParameters, ZoneConfig


def compute_logit_shares(
    fares: np.ndarray,
    quality_shifts: np.ndarray,
    lambda_sensitivity: float,
    reference_fare: float,
) -> np.ndarray:
    """Compute logit choice probabilities across fleets staged in a zone (Equation 1).

    s_i = exp(theta_i - lambda * p_i / p_0) / sum_j exp(theta_j - lambda * p_j / p_0)
    """
    utilities = quality_shifts - (lambda_sensitivity * fares / reference_fare)
    # Numerical stability shift
    shifted_u = utilities - np.max(utilities)
    exp_u = np.exp(shifted_u)
    return exp_u / np.sum(exp_u)


def compute_zone_demand(
    base_demand: float,
    average_fare: float,
    reference_fare: float,
    market_elasticity: float,
) -> float:
    """Compute price-elastic total zone market demand M_z (Equation 1).

    M_z = d_z * [1 - beta * ((p_tilde_z - p0) / p0)]_+
    """
    elastic_factor = 1.0 - market_elasticity * ((average_fare - reference_fare) / reference_fare)
    return max(0.0, float(base_demand * max(0.0, elastic_factor)))


def compute_allocated_quantities(
    nominal_demands: np.ndarray,
    capacities: np.ndarray,
    spillover_rate: float,
) -> np.ndarray:
    """Allocate riders taking into account fleet capacity limits and competitor spillover (Equation 2).

    q_i = min{K_i, s_i * M_z + rho * sum_{j != i} [s_j * M_z - K_j]_+}
    """
    n_fleets = len(nominal_demands)
    allocated = np.zeros(n_fleets, dtype=float)
    unserved = np.maximum(0.0, nominal_demands - capacities)

    for i in range(n_fleets):
        rival_spillover = spillover_rate * (np.sum(unserved) - unserved[i])
        effective_demand = nominal_demands[i] + rival_spillover
        allocated[i] = min(capacities[i], effective_demand)

    return allocated


def compute_fleet_payoffs(
    fares: np.ndarray,
    costs_per_ride: np.ndarray,
    capacities: np.ndarray,
    fixed_costs_per_cap: np.ndarray,
    allocated_rides: np.ndarray,
) -> np.ndarray:
    """Compute net economic profits for each fleet (Equation 2).

    u_i(a_i, a_{-i}) = (p_i - c_i) * q_i - f * K_i
    """
    return (fares - costs_per_ride) * allocated_rides - (fixed_costs_per_cap * capacities)


def evaluate_market_round(
    staged_fleets: List[FleetConfig],
    fares: np.ndarray,
    base_demand: float,
    params: MarketParameters,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate market outcome for a single zone with staged fleets.

    Returns:
        shares: s_i for each fleet
        quantities: q_i served rides
        payoffs: u_i economic profits
    """
    n = len(staged_fleets)
    if n == 0:
        return np.array([]), np.array([]), np.array([])

    if n == 1:
        # Monopolist in zone: s_i = 1
        fleet = staged_fleets[0]
        fare = float(fares[0])
        mz = compute_zone_demand(base_demand, fare, params.reference_fare, params.market_elasticity)
        served = min(fleet.capacity, mz)
        payoff = (fare - fleet.cost_per_ride) * served - (fleet.fixed_cost_per_cap * fleet.capacity)
        return np.array([1.0]), np.array([served]), np.array([payoff])

    qualities = np.array([f.quality_shift for f in staged_fleets], dtype=float)
    capacities = np.array([f.capacity for f in staged_fleets], dtype=float)
    costs = np.array([f.cost_per_ride for f in staged_fleets], dtype=float)
    fixed_costs = np.array([f.fixed_cost_per_cap for f in staged_fleets], dtype=float)

    # 1. Logit shares
    shares = compute_logit_shares(fares, qualities, params.price_sensitivity, params.reference_fare)

    # 2. Average price and zone demand
    p_tilde = float(np.sum(shares * fares))
    mz = compute_zone_demand(base_demand, p_tilde, params.reference_fare, params.market_elasticity)

    # 3. Allocation with capacity and spillover
    nominal = shares * mz
    quantities = compute_allocated_quantities(nominal, capacities, params.spillover_rate)

    # 4. Payoffs
    payoffs = compute_fleet_payoffs(fares, costs, capacities, fixed_costs, quantities)

    return shares, quantities, payoffs


def generate_bimatrix_game(
    fleet_a: FleetConfig,
    fleet_b: FleetConfig,
    actions_a: List[Tuple[str, float]],  # List of (zone_name, fare)
    actions_b: List[Tuple[str, float]],  # List of (zone_name, fare)
    zones: Dict[str, ZoneConfig],
    params: MarketParameters,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate payoff bimatrix (U_A, U_B) across discrete strategy spaces.

    Each action is a tuple: (staging_zone, fare).
    """
    m = len(actions_a)
    n = len(actions_b)
    ua = np.zeros((m, n), dtype=float)
    ub = np.zeros((m, n), dtype=float)

    for i, (za, pa) in enumerate(actions_a):
        for j, (zb, pb) in enumerate(actions_b):
            if za == zb:
                # Direct competition in the same zone
                zone = zones[za]
                _, q, u = evaluate_market_round(
                    staged_fleets=[fleet_a, fleet_b],
                    fares=np.array([pa, pb], dtype=float),
                    base_demand=zone.base_demand,
                    params=params,
                )
                ua[i, j] = u[0]
                ub[i, j] = u[1]
            else:
                # Fleets stage in different zones -> Each is a local monopolist
                zone_a = zones[za]
                zone_b = zones[zb]
                _, _, u_a = evaluate_market_round([fleet_a], np.array([pa]), zone_a.base_demand, params)
                _, _, u_b = evaluate_market_round([fleet_b], np.array([pb]), zone_b.base_demand, params)
                ua[i, j] = u_a[0]
                ub[i, j] = u_b[0]

    return ua, ub
