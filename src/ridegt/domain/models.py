"""Core data models and configuration classes for the RideGT ecosystem."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


@dataclass
class ZoneConfig:
    """Configuration for an urban demand zone."""
    name: str                       # e.g., "Downtown", "Airport", "Suburb"
    base_demand: float = 1200.0     # dz: base rides per hour
    reference_fare: float = 20.0    # p0: reference market fare


@dataclass
class FleetConfig:
    """Parameters defining a ride-sharing fleet (Uber-like driver marketplace or Waymo-like robotaxi)."""
    name: str                       # e.g., "Fleet A (Uber-like)", "Fleet B (Waymo-like)"
    capacity: float = 800.0         # Ki: maximum rides per hour
    cost_per_ride: float = 8.0      # ci: marginal cost per ride
    fixed_cost_per_cap: float = 1.0 # f: fixed overhead cost per unit capacity
    quality_shift: float = 0.0      # theta_i: service quality shift (bonus incentive)


@dataclass
class MarketParameters:
    """Elasticity and behavioral parameters for the ride-sharing demand system."""
    price_sensitivity: float = 0.15 # lambda: rider price sensitivity in logit choice
    market_elasticity: float = 0.30 # beta: market-wide demand elasticity
    spillover_rate: float = 0.60    # rho: share of rival's unserved demand captured
    reference_fare: float = 20.0    # p0: market benchmark fare


@dataclass
class RoadLink:
    """Directed link in the urban transportation network."""
    id: int
    source: str
    target: str
    free_flow_time: float           # t0_e: free-flow travel latency
    capacity: float                 # c_e: vehicle capacity
    alpha: float = 0.15             # BPR coefficient
    beta: float = 4.0               # BPR exponent (typically 4.0)

    def travel_time(self, flow: float) -> float:
        """Compute BPR travel time: t_e(x_e) = t0_e * [1 + alpha * (x_e / c_e)^beta]."""
        if self.capacity <= 1e-9:
            return float('inf') if flow > 0 else self.free_flow_time
        return self.free_flow_time * (1.0 + self.alpha * ((flow / self.capacity) ** self.beta))

    def marginal_travel_time(self, flow: float) -> float:
        """Compute derivative dt_e/dx_e for marginal social cost pricing (Pigouvian tolls)."""
        if self.capacity <= 1e-9:
            return 0.0
        return (self.free_flow_time * self.alpha * self.beta / self.capacity) * (
            (flow / self.capacity) ** (self.beta - 1.0)
        )

    def beckmann_integral(self, flow: float) -> float:
        """Compute the integral integral_0^{x_e} t_e(w) dw used in the Beckmann potential."""
        if self.capacity <= 1e-9:
            return 0.0
        # integral t0 * (1 + alpha * (w/c)^beta) dw = t0 * [w + (alpha / (c^beta * (beta + 1))) * w^(beta + 1)]
        return self.free_flow_time * (
            flow + (self.alpha / ((self.capacity ** self.beta) * (self.beta + 1.0))) * (flow ** (self.beta + 1.0))
        )
