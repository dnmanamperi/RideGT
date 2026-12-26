"""Module 1C Solvers: Wardrop User Equilibrium, Social Optimum, Price of Anarchy (PoA), and Braess's Paradox."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from ridegt.domain.network import UrbanRoadNetwork


@dataclass
class EquilibriumFlowResult:
    """Result of solving for traffic assignment equilibrium."""
    path_flows: np.ndarray       # f_p for all p in P
    link_flows: np.ndarray       # x_e for all e in E
    link_travel_times: np.ndarray# t_e(x_e)
    path_costs: np.ndarray       # C_p(f)
    total_travel_time: float     # TC = sum_e x_e * t_e(x_e)
    is_user_equilibrium: bool    # True for Wardrop UE, False for Social Optimum


@dataclass
class PoAResult:
    """Comparison between User Equilibrium and Social Optimum."""
    demand: float
    ue_result: EquilibriumFlowResult
    so_result: EquilibriumFlowResult
    price_of_anarchy: float      # PoA = TC(x^UE) / TC(x^SO) >= 1.0


@dataclass
class BraessParadoxResult:
    """Analysis of Braess's paradox under varying bridge capacity."""
    bridge_capacities: List[float]
    travel_times_without_bridge: float
    travel_times_with_bridge: List[float]
    paradox_occurs: bool
    max_latency_increase_percent: float


class NetworkCongestionSolver:
    """Solves Beckmann potential for Wardrop User Equilibrium and Total Cost for Social Optimum."""

    def __init__(self, network: Optional[UrbanRoadNetwork] = None):
        self.network = network or UrbanRoadNetwork()

    def solve_wardrop_ue(self, demand: float, tol: float = 1e-6) -> EquilibriumFlowResult:
        """Compute Selfish Wardrop User Equilibrium (Equation 7).

        x^UE = arg min_{x >= 0, sum f_p = d} sum_e integral_0^{x_e} t_e(w) dw
        """
        num_paths = self.network.num_paths

        def beckmann_obj(f: np.ndarray) -> float:
            x = self.network.link_flows_from_path_flows(f)
            total_pot = 0.0
            for i, link in enumerate(self.network.links):
                total_pot += link.beckmann_integral(x[i])
            return float(total_pot)

        def beckmann_grad(f: np.ndarray) -> np.ndarray:
            # d(obj)/df_p = sum_e delta_{ep} * t_e(x_e) = C_p(f)
            x = self.network.link_flows_from_path_flows(f)
            t_link = self.network.compute_link_travel_times(x)
            return self.network.compute_path_costs(t_link)

        f0 = np.ones(num_paths) * (demand / num_paths)
        bounds = [(0.0, demand) for _ in range(num_paths)]
        constraints = [{"type": "eq", "fun": lambda f: np.sum(f) - demand}]

        res = minimize(
            beckmann_obj,
            f0,
            jac=beckmann_grad,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": tol, "maxiter": 1000},
        )

        f_opt = np.maximum(0.0, res.x)
        f_opt = f_opt * (demand / np.sum(f_opt)) # Project onto simplex
        x_opt = self.network.link_flows_from_path_flows(f_opt)
        t_links = self.network.compute_link_travel_times(x_opt)
        c_paths = self.network.compute_path_costs(t_links)
        tc = self.network.compute_total_system_travel_time(x_opt)

        return EquilibriumFlowResult(
            path_flows=f_opt,
            link_flows=x_opt,
            link_travel_times=t_links,
            path_costs=c_paths,
            total_travel_time=tc,
            is_user_equilibrium=True,
        )

    def solve_social_optimum(self, demand: float, tol: float = 1e-6) -> EquilibriumFlowResult:
        """Compute Social Optimum flow minimizing Total Travel Time (Equation 7).

        x^SO = arg min_{x >= 0, sum f_p = d} sum_e x_e * t_e(x_e)
        """
        num_paths = self.network.num_paths

        def total_cost_obj(f: np.ndarray) -> float:
            x = self.network.link_flows_from_path_flows(f)
            return self.network.compute_total_system_travel_time(x)

        def total_cost_grad(f: np.ndarray) -> np.ndarray:
            # d(TC)/df_p = sum_e delta_{ep} * [ t_e(x_e) + x_e * t'_e(x_e) ]
            x = self.network.link_flows_from_path_flows(f)
            t_link = self.network.compute_link_travel_times(x)
            mc_link = np.zeros_like(t_link)
            for i, link in enumerate(self.network.links):
                mc_link[i] = t_link[i] + x[i] * link.marginal_travel_time(x[i])
            return self.network.delta.T @ mc_link

        f0 = np.ones(num_paths) * (demand / num_paths)
        bounds = [(0.0, demand) for _ in range(num_paths)]
        constraints = [{"type": "eq", "fun": lambda f: np.sum(f) - demand}]

        res = minimize(
            total_cost_obj,
            f0,
            jac=total_cost_grad,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": tol, "maxiter": 1000},
        )

        f_opt = np.maximum(0.0, res.x)
        f_opt = f_opt * (demand / np.sum(f_opt))
        x_opt = self.network.link_flows_from_path_flows(f_opt)
        t_links = self.network.compute_link_travel_times(x_opt)
        c_paths = self.network.compute_path_costs(t_links)
        tc = self.network.compute_total_system_travel_time(x_opt)

        return EquilibriumFlowResult(
            path_flows=f_opt,
            link_flows=x_opt,
            link_travel_times=t_links,
            path_costs=c_paths,
            total_travel_time=tc,
            is_user_equilibrium=False,
        )

    def compute_price_of_anarchy(self, demand: float) -> PoAResult:
        """Compute PoA(d) = TC(x^UE) / TC(x^SO) >= 1.0."""
        ue = self.solve_wardrop_ue(demand)
        so = self.solve_social_optimum(demand)
        poa = ue.total_travel_time / max(1e-9, so.total_travel_time)
        return PoAResult(demand=demand, ue_result=ue, so_result=so, price_of_anarchy=float(poa))

    def test_braess_paradox(
        self,
        demand: float = 3000.0,
        bridge_capacities: Optional[List[float]] = None,
    ) -> BraessParadoxResult:
        """Test Braess's Paradox by comparing travel times with zero bridge capacity vs. active bridge."""
        if bridge_capacities is None:
            bridge_capacities = [500.0, 1000.0, 1500.0, 2000.0, 2500.0]

        # Case 1: Without bridge (capacity = 0)
        self.network.set_bridge_capacity(0.0)
        ue_no_bridge = self.solve_wardrop_ue(demand)
        base_tc = ue_no_bridge.total_travel_time

        # Case 2: With bridge at various capacities
        bridge_tcs = []
        paradox = False
        max_increase = 0.0

        for cap in bridge_capacities:
            self.network.set_bridge_capacity(cap)
            ue_with_bridge = self.solve_wardrop_ue(demand)
            tc_b = ue_with_bridge.total_travel_time
            bridge_tcs.append(tc_b)
            if tc_b > base_tc + 1e-4:
                paradox = True
                pct = ((tc_b - base_tc) / base_tc) * 100.0
                if pct > max_increase:
                    max_increase = pct

        return BraessParadoxResult(
            bridge_capacities=bridge_capacities,
            travel_times_without_bridge=base_tc,
            travel_times_with_bridge=bridge_tcs,
            paradox_occurs=paradox,
            max_latency_increase_percent=max_increase,
        )
