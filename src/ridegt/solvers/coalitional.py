"""Module 5 Solvers: Coalitional Game Theory, Core Non-Emptiness LP, Exact & Monte Carlo Shapley Value."""

from __future__ import annotations
import math
import time
import itertools
import numpy as np
from scipy.optimize import linprog
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Callable


@dataclass
class CoreResult:
    """Result of testing Core non-emptiness via Linear Programming."""
    is_core_non_empty: bool              # True if feasible imputation exists
    sample_core_imputation: Optional[np.ndarray]  # Imputation x in Core
    grand_coalition_value: float         # v(N)
    num_coalitions_tested: int           # 2^N - 1


@dataclass
class ShapleyComparisonResult:
    """Comparison between Exact Shapley Value and Monte Carlo Permutation Estimator."""
    exact_shapley: Optional[np.ndarray]  # Exact phi_i for N <= 14
    mc_shapley: np.ndarray               # Monte Carlo estimate
    exact_runtime_seconds: Optional[float]
    mc_runtime_seconds: float
    max_absolute_error: Optional[float]  # max |phi_exact - phi_mc|
    efficiency_check: float              # sum phi_i vs. v(N)


class CarpoolCoalitionSolver:
    """Defines domain characteristic function v(S), Core LP, and Shapley Value solvers.

    Domain characteristic function v(S):
      Riders traveling along a common corridor can carpool into shared vehicles.
      Solo ride fare = p_solo * |S|.
      Shared vehicles needed = ceil(|S| / vehicle_capacity).
      Cost of pooled vehicles = ceil(|S| / vehicle_capacity) * p_pool.
      v(S) = max(0, p_solo * |S| - ceil(|S| / vehicle_capacity) * p_pool) + subadditive synergy.
    """

    def __init__(
        self,
        num_agents: int = 10,
        vehicle_capacity: int = 3,
        solo_fare: float = 25.0,
        pooled_vehicle_cost: float = 35.0,
        distance_decay: float = 0.95,
    ):
        self.N = num_agents
        self.capacity = vehicle_capacity
        self.solo_fare = solo_fare
        self.pooled_cost = pooled_vehicle_cost
        self.decay = distance_decay

    def v(self, coalition: Tuple[int, ...]) -> float:
        """Characteristic function v(S): fare savings achieved by coalition S."""
        size = len(coalition)
        if size <= 1:
            return 0.0

        num_vehicles = math.ceil(size / self.capacity)
        solo_cost = size * self.solo_fare
        shared_cost = num_vehicles * self.pooled_cost

        # Synergy factor based on corridor proximity
        synergy = 1.0 + 0.05 * min(size, 4)
        savings = (solo_cost - shared_cost) * synergy
        return max(0.0, float(savings))

    def solve_core_lp(self) -> CoreResult:
        """Formulate and solve LP with 2^N - 1 coalition constraints to test Core non-emptiness.

        Variables: x_1, ..., x_N (imputation payoffs allocated to each agent).
        Efficiency constraint:
          sum_{i in N} x_i = v(N)
        Coalitional rationality constraints for every non-empty S subset of N:
          sum_{i in S} x_i >= v(S)   <=>   - sum_{i in S} x_i <= - v(S)
        Individual rationality:
          x_i >= v({i}) = 0
        """
        N = self.N
        num_coalitions = (1 << N) - 1
        v_grand = self.v(tuple(range(N)))

        # Variables: x of length N
        # We can use feasibility LP: min 0 s.t. constraints
        c = np.zeros(N)

        # Build A_ub and b_ub for all 2^N - 2 proper non-empty subsets
        # We exclude the empty set and the grand coalition (handled as equality)
        A_ub_list = []
        b_ub_list = []

        for size in range(1, N):
            for subset in itertools.combinations(range(N), size):
                row = np.zeros(N)
                for member in subset:
                    row[member] = -1.0 # - sum_{i in S} x_i <= - v(S)
                A_ub_list.append(row)
                b_ub_list.append(-self.v(subset))

        A_ub = np.array(A_ub_list)
        b_ub = np.array(b_ub_list)

        # Equality: sum x_i = v(N)
        A_eq = np.ones((1, N))
        b_eq = np.array([v_grand])

        bounds = [(0.0, None) for _ in range(N)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

        return CoreResult(
            is_core_non_empty=res.success,
            sample_core_imputation=res.x if res.success else None,
            grand_coalition_value=v_grand,
            num_coalitions_tested=num_coalitions,
        )

    def compute_exact_shapley_value(self) -> Tuple[np.ndarray, float]:
        """Compute exact Shapley value using marginal contributions over all subsets (O(2^N)).

        phi_i(v) = sum_{S subset N \\ {i}} (|S|! * (N - |S| - 1)! / N!) * [v(S union {i}) - v(S)]
        """
        N = self.N
        start_time = time.perf_counter()
        phi = np.zeros(N, dtype=float)
        fact_N = math.factorial(N)

        # Cache coalition values
        for i in range(N):
            other_agents = [j for j in range(N) if j != i]
            for s_size in range(N):
                weight = (math.factorial(s_size) * math.factorial(N - s_size - 1)) / fact_N
                for subset in itertools.combinations(other_agents, s_size):
                    v_without = self.v(subset)
                    v_with = self.v(subset + (i,))
                    phi[i] += weight * (v_with - v_without)

        elapsed = time.perf_counter() - start_time
        return phi, elapsed

    def compute_monte_carlo_shapley_value(
        self,
        num_permutations: int = 2000,
        seed: int = 42,
    ) -> Tuple[np.ndarray, float]:
        """Estimate Shapley value using Castro et al. (2009) Monte Carlo Permutation Estimator."""
        N = self.N
        rng = np.random.default_rng(seed)
        start_time = time.perf_counter()

        marginal_sums = np.zeros(N, dtype=float)

        for _ in range(num_permutations):
            perm = rng.permutation(N)
            current_coalition: List[int] = []
            prev_v = 0.0

            for agent in perm:
                current_coalition.append(agent)
                curr_v = self.v(tuple(current_coalition))
                marginal = curr_v - prev_v
                marginal_sums[agent] += marginal
                prev_v = curr_v

        phi_mc = marginal_sums / num_permutations
        elapsed = time.perf_counter() - start_time

        return phi_mc, elapsed

    def compare_exact_and_monte_carlo(
        self,
        num_permutations: int = 2000,
    ) -> ShapleyComparisonResult:
        """Compare Exact and Monte Carlo Shapley calculations."""
        mc_phi, mc_time = self.compute_monte_carlo_shapley_value(num_permutations=num_permutations)
        v_N = self.v(tuple(range(self.N)))

        if self.N <= 12: # Feasible for exact O(2^N)
            exact_phi, exact_time = self.compute_exact_shapley_value()
            max_err = float(np.max(np.abs(exact_phi - mc_phi)))
            return ShapleyComparisonResult(
                exact_shapley=exact_phi,
                mc_shapley=mc_phi,
                exact_runtime_seconds=exact_time,
                mc_runtime_seconds=mc_time,
                max_absolute_error=max_err,
                efficiency_check=float(np.sum(exact_phi) - v_N),
            )
        else:
            return ShapleyComparisonResult(
                exact_shapley=None,
                mc_shapley=mc_phi,
                exact_runtime_seconds=None,
                mc_runtime_seconds=mc_time,
                max_absolute_error=None,
                efficiency_check=float(np.sum(mc_phi) - v_N),
            )
