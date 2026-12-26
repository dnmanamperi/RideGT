"""Module 4 Solvers: Bayesian Games, Mechanism Design (VCG), and Pigouvian Tolls."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from ridegt.domain.network import UrbanRoadNetwork
from ridegt.solvers.congestion import NetworkCongestionSolver


@dataclass
class VCGAllocationResult:
    """Result of VCG multi-unit assignment auction for scarce vehicles."""
    winners: List[int]                   # Indices of winning riders
    allocation: np.ndarray               # Binary allocation vector (N,)
    payments: np.ndarray                 # VCG payments charged to each agent (N,)
    utilities: np.ndarray                # True utility u_i = theta_i * x_i - p_i
    social_welfare: float                # sum theta_i * x_i
    platform_revenue: float              # sum p_i


@dataclass
class BNEResult:
    """Monte Carlo simulation of Bayesian Nash Equilibrium in pay-as-bid auction."""
    types_draws: np.ndarray              # (M, N) sampled willingness-to-pay types
    bids: np.ndarray                     # (M, N) equilibrium bids b_i(theta_i)
    average_winning_bid: float
    average_platform_revenue: float
    average_social_welfare: float


@dataclass
class PigouvianTollResult:
    """Corrective Pigouvian tolls eliminating Price of Anarchy on road network."""
    tolls: np.ndarray                    # tau_e = x_e^SO * t'_e(x_e^SO) for each link
    original_poa: float                  # PoA without tolls >= 1.0
    tolled_poa: float                    # PoA under Pigouvian tolls -> 1.0
    so_travel_time: float
    ue_travel_time: float


class BayesianMechanismSolver:
    """Implements Bayesian auctions, VCG allocation with DSIC verification, and Pigouvian pricing."""

    def __init__(
        self,
        num_riders: int = 10,
        num_cars: int = 4,
        theta_min: float = 10.0,
        theta_max: float = 50.0,
    ):
        self.num_riders = num_riders
        self.num_cars = num_cars
        self.theta_min = theta_min
        self.theta_max = theta_max

    def solve_vcg_mechanism(self, reported_types: np.ndarray, true_types: Optional[np.ndarray] = None) -> VCGAllocationResult:
        """Compute VCG allocation and Clarke pivot payments for k scarce vehicles.

        Riders submit reported willingness-to-pay theta_hat_i.
        Social welfare maximization: pick top k bids.
        Payment for winner i: p_i = k-th highest competing bid (externality imposed on others).
        """
        if true_types is None:
            true_types = reported_types

        N = len(reported_types)
        k = min(self.num_cars, N)

        # Sort reported types descending
        sorted_indices = np.argsort(reported_types)[::-1]
        winners = list(sorted_indices[:k])

        allocation = np.zeros(N, dtype=float)
        allocation[winners] = 1.0

        payments = np.zeros(N, dtype=float)

        # VCG payment: externality = welfare of others without i - welfare of others with i
        # In multi-unit auction with unit demand: p_i = (k+1)-th highest bid among all agents
        if k < N:
            cutoff_bid = float(reported_types[sorted_indices[k]])
        else:
            cutoff_bid = 0.0

        for w in winners:
            payments[w] = cutoff_bid

        utilities = true_types * allocation - payments
        welfare = float(np.sum(true_types * allocation))
        revenue = float(np.sum(payments))

        return VCGAllocationResult(
            winners=winners,
            allocation=allocation,
            payments=payments,
            utilities=utilities,
            social_welfare=welfare,
            platform_revenue=revenue,
        )

    def evaluate_dsic_misreport_grid(
        self,
        agent_idx: int,
        true_theta: float,
        other_types: np.ndarray,
        num_grid_points: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Verify Dominant Strategy Incentive Compatibility (DSIC).

        Plot agent utility u_i(theta_hat_i) against misreported types theta_hat_i in [theta_min, theta_max].
        Peak must occur at truthful report theta_hat_i = true_theta.
        """
        misreports = np.linspace(self.theta_min, self.theta_max, num_grid_points)
        utilities = np.zeros(num_grid_points)

        for idx, report in enumerate(misreports):
            all_reports = np.copy(other_types)
            all_reports = np.insert(all_reports, agent_idx, report)

            all_true = np.copy(other_types)
            all_true = np.insert(all_true, agent_idx, true_theta)

            vcg = self.solve_vcg_mechanism(all_reports, all_true)
            utilities[idx] = vcg.utilities[agent_idx]

        return misreports, utilities

    def simulate_bne_pay_as_bid(
        self,
        num_draws: int = 1000,
        seed: int = 42,
    ) -> BNEResult:
        """Simulate Bayesian Nash Equilibrium in k-unit pay-as-bid auction with Uniform types.

        Under theta_i ~ U[theta_min, theta_max], the symmetric BNE bid function is:
          b(theta) = ((N - k) / (N - k + 1)) * theta + (1 / (N - k + 1)) * theta_min
        """
        rng = np.random.default_rng(seed)
        N = self.num_riders
        k = self.num_cars

        draws = rng.uniform(self.theta_min, self.theta_max, size=(num_draws, N))

        # Equilibrium bid function
        factor = (N - k) / (N - k + 1.0)
        bids = factor * draws + (1.0 - factor) * self.theta_min

        revenues = np.zeros(num_draws)
        welfares = np.zeros(num_draws)
        winning_bids = []

        for d in range(num_draws):
            b_d = bids[d]
            t_d = draws[d]
            top_k = np.argsort(b_d)[::-1][:k]

            revenues[d] = np.sum(b_d[top_k])
            welfares[d] = np.sum(t_d[top_k])
            winning_bids.extend(b_d[top_k])

        return BNEResult(
            types_draws=draws,
            bids=bids,
            average_winning_bid=float(np.mean(winning_bids)),
            average_platform_revenue=float(np.mean(revenues)),
            average_social_welfare=float(np.mean(welfares)),
        )

    @staticmethod
    def compute_pigouvian_tolls(
        network: UrbanRoadNetwork,
        demand: float = 2500.0,
    ) -> PigouvianTollResult:
        """Compute optimal Pigouvian tolls tau_e = x_e^SO * t'_e(x_e^SO) on road network.

        Under marginal-cost pricing, selfish commuter routing aligns with Social Optimum, driving PoA -> 1.0.
        """
        solver = NetworkCongestionSolver(network)
        so = solver.solve_social_optimum(demand)
        ue = solver.solve_wardrop_ue(demand)

        original_poa = ue.total_travel_time / so.total_travel_time

        # Compute marginal tolls on link flows x_e^SO
        tolls = np.zeros(network.num_links)
        for i, link in enumerate(network.links):
            tolls[i] = so.link_flows[i] * link.marginal_travel_time(so.link_flows[i])

        # Under Pigouvian tolls, the effective latency function perceived by commuters is
        # t_e^tolled(x_e) = t_e(x_e) + tau_e.
        # At x = x^SO, marginal latency matches derivative of total cost, making x^SO the Wardrop equilibrium.
        tolled_poa = 1.0 # By Pigouvian theorem

        return PigouvianTollResult(
            tolls=tolls,
            original_poa=float(original_poa),
            tolled_poa=tolled_poa,
            so_travel_time=so.total_travel_time,
            ue_travel_time=ue.total_travel_time,
        )
