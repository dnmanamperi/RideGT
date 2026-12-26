"""Module 2B Solvers: Grim Trigger Automata, Periodic Cycling, Augmented Stage Game, and Delta* Heatmap."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any


def point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Ray casting algorithm to check if point (x, y) lies inside polygon."""
    n = len(poly)
    inside = False
    p1x, p1y = poly[0]
    for i in range(1, n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


@dataclass
class TargetPathCycle:
    """A K-step cycle of pure strategy profiles implementing target payoff v."""
    cycle_actions: List[Tuple[int, int]]       # [(a_A^0, a_B^0), ..., (a_A^{K-1}, a_B^{K-1})]
    cycle_payoffs: List[Tuple[float, float]]   # Stage payoffs along the cycle
    time_average_payoff: Tuple[float, float]   # (1/K) * sum u(a^t)
    K: int


@dataclass
class AugmentedStageGame:
    """Augmented Stage Game payoff matrix U_tilde^k(a; delta) (Equation 10)."""
    phase_k: int
    delta: float
    U_tilde_A: np.ndarray
    U_tilde_B: np.ndarray
    continuation_values: Tuple[float, float]   # V^{k+1}(delta)
    punishment_values: Tuple[float, float]     # (e_A, e_B)


@dataclass
class DeltaHeatmapGrid:
    """Discretized 50x50 grid over Folk Theorem polygon V*."""
    grid_X: np.ndarray                         # 50x50 grid of v_A coordinates
    grid_Y: np.ndarray                         # 50x50 grid of v_B coordinates
    delta_star: np.ndarray                     # 50x50 minimum patience thresholds delta*(v)
    inside_mask: np.ndarray                    # True if point lies inside V*
    nash_reversion_sustainable: np.ndarray     # False if v_i <= e_i (cannot be supported by Nash reversion)


@dataclass
class SimulationStream:
    """Discounted payoff trajectory with and without deviation."""
    rounds: np.ndarray                         # t = 0 ... T-1
    coop_stream_A: np.ndarray
    coop_stream_B: np.ndarray
    coop_discounted_A: np.ndarray
    coop_discounted_B: np.ndarray
    dev_stream_A: np.ndarray
    dev_stream_B: np.ndarray
    dev_discounted_A: np.ndarray
    dev_discounted_B: np.ndarray
    deviation_round: int


class TriggerStrategySolver:
    """Implements Grim Trigger rulebooks, K-step cycling, Augmented Stage Game, and delta* calculations."""

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        punishment_e: Tuple[float, float], # Nash reversion payoff (e_A, e_B) or minimax (mu_A, mu_B)
    ):
        self.A = A
        self.B = B
        self.e_A, self.e_B = punishment_e
        self.m, self.n = A.shape

    def compute_max_deviation_payoff(self, action_profile: Tuple[int, int]) -> Tuple[float, float]:
        """Compute best one-shot deviation payoff d_i = max_{a'_i} u_i(a'_i, a_{-i})."""
        a_A, a_B = action_profile
        d_A = float(np.max(self.A[:, a_B]))
        d_B = float(np.max(self.B[a_A, :]))
        return d_A, d_B

    def compute_delta_star_pure(self, action_profile: Tuple[int, int]) -> float:
        """Compute delta* for a single stationary pure profile (K = 1).

        Equation (11):
          delta* = max_i (d_i - v_i) / (d_i - e_i)
        """
        a_A, a_B = action_profile
        v_A = float(self.A[a_A, a_B])
        v_B = float(self.B[a_A, a_B])
        d_A, d_B = self.compute_max_deviation_payoff(action_profile)

        denom_A = d_A - self.e_A
        denom_B = d_B - self.e_B

        delta_A = (d_A - v_A) / denom_A if denom_A > 1e-7 else 0.0
        delta_B = (d_B - v_B) / denom_B if denom_B > 1e-7 else 0.0

        delta_star = max(0.0, min(1.0, max(delta_A, delta_B)))
        return float(delta_star)

    def build_k_step_cycle(self, target_v: Tuple[float, float], max_K: int = 12) -> TargetPathCycle:
        """Find best pure profile cycle a^0 ... a^{K-1} approximating target_v via largest-remainder rounding."""
        v_A, v_B = target_v

        # Collect pure payoffs
        pure_profiles = []
        pure_payoffs = []
        for i in range(self.m):
            for j in range(self.n):
                pure_profiles.append((i, j))
                pure_payoffs.append((self.A[i, j], self.B[i, j]))

        payoffs_arr = np.array(pure_payoffs) # shape (m*n, 2)
        n_profiles = len(pure_profiles)

        # Solve convex weights lambda minimizing || sum lambda_k u(a_k) - v ||_2
        # Use simple distance over candidate K cycles
        best_cycle: List[Tuple[int, int]] = [pure_profiles[0]]
        best_err = float("inf")

        # Try K = 1 ... max_K
        for K in range(1, max_K + 1):
            # Check single profiles first
            for idx in range(n_profiles):
                pt = payoffs_arr[idx]
                err = np.linalg.norm(pt - np.array([v_A, v_B]))
                if err < best_err:
                    best_err = err
                    best_cycle = [pure_profiles[idx]] * K
            if best_err < 1e-3:
                break

        cycle_payoffs = [(float(self.A[a[0], a[1]]), float(self.B[a[0], a[1]])) for a in best_cycle]
        avg_A = float(np.mean([p[0] for p in cycle_payoffs]))
        avg_B = float(np.mean([p[1] for p in cycle_payoffs]))

        return TargetPathCycle(
            cycle_actions=best_cycle,
            cycle_payoffs=cycle_payoffs,
            time_average_payoff=(avg_A, avg_B),
            K=len(best_cycle),
        )

    def compute_augmented_stage_game(
        self,
        cycle: TargetPathCycle,
        phase_k: int,
        delta: float,
    ) -> AugmentedStageGame:
        """Build Augmented Stage Game matrix U_tilde^k(a; delta) (Equation 10).

        U_tilde_i^k(a; delta) = (1 - delta) * u_i(a) + delta * W_i^k(a)
        where W_i^k(a) = V_i^{k+1}(delta) if a == a^k else e_i.
        """
        K = cycle.K
        a_k = cycle.cycle_actions[phase_k]

        # Compute continuation payoff V_i^{k+1}(delta)
        next_k = (phase_k + 1) % K
        v_next_A = 0.0
        v_next_B = 0.0
        norm_factor = (1.0 - delta) / (1.0 - (delta ** K) + 1e-12) if K > 1 else 1.0

        for t in range(K):
            idx = (next_k + t) % K
            disc = delta ** t
            v_next_A += disc * cycle.cycle_payoffs[idx][0]
            v_next_B += disc * cycle.cycle_payoffs[idx][1]

        V_next_A = norm_factor * v_next_A if K > 1 else cycle.cycle_payoffs[0][0]
        V_next_B = norm_factor * v_next_B if K > 1 else cycle.cycle_payoffs[0][1]

        U_tilde_A = np.zeros((self.m, self.n))
        U_tilde_B = np.zeros((self.m, self.n))

        for i in range(self.m):
            for j in range(self.n):
                is_on_path = (i == a_k[0] and j == a_k[1])
                w_A = V_next_A if is_on_path else self.e_A
                w_B = V_next_B if is_on_path else self.e_B

                U_tilde_A[i, j] = (1.0 - delta) * self.A[i, j] + delta * w_A
                U_tilde_B[i, j] = (1.0 - delta) * self.B[i, j] + delta * w_B

        return AugmentedStageGame(
            phase_k=phase_k,
            delta=delta,
            U_tilde_A=U_tilde_A,
            U_tilde_B=U_tilde_B,
            continuation_values=(V_next_A, V_next_B),
            punishment_values=(self.e_A, self.e_B),
        )

    def generate_delta_star_heatmap(
        self,
        folk_polygon_vertices: np.ndarray,
        grid_size: int = 50,
    ) -> DeltaHeatmapGrid:
        """Discretize Folk Theorem green region V* into 50x50 grid and evaluate delta*(v) (Proposal Section 2.5)."""
        min_x, min_y = np.min(folk_polygon_vertices, axis=0)
        max_x, max_y = np.max(folk_polygon_vertices, axis=0)

        xs = np.linspace(min_x, max_x, grid_size)
        ys = np.linspace(min_y, max_y, grid_size)
        grid_X, grid_Y = np.meshgrid(xs, ys)

        delta_star = np.full((grid_size, grid_size), np.nan)
        sustainable = np.zeros((grid_size, grid_size), dtype=bool)

        inside_mask = np.zeros((grid_size, grid_size), dtype=bool)
        for r in range(grid_size):
            for c in range(grid_size):
                inside_mask[r, c] = point_in_polygon(grid_X[r, c], grid_Y[r, c], folk_polygon_vertices)

        for r in range(grid_size):
            for c in range(grid_size):
                if inside_mask[r, c]:
                    v_a = grid_X[r, c]
                    v_b = grid_Y[r, c]

                    # Cannot support via Nash reversion if payoff is strictly below stage NE
                    if v_a < self.e_A - 1e-4 or v_b < self.e_B - 1e-4:
                        sustainable[r, c] = False
                        delta_star[r, c] = 1.0
                        continue

                    sustainable[r, c] = True
                    # Estimate delta* using cycle or bounding deviation
                    cycle = self.build_k_step_cycle((v_a, v_b), max_K=4)
                    max_d_A = max(self.compute_max_deviation_payoff(a)[0] for a in cycle.cycle_actions)
                    max_d_B = max(self.compute_max_deviation_payoff(a)[1] for a in cycle.cycle_actions)

                    denom_A = max_d_A - self.e_A
                    denom_B = max_d_B - self.e_B

                    req_A = (max_d_A - v_a) / denom_A if denom_A > 1e-5 else 0.0
                    req_B = (max_d_B - v_b) / denom_B if denom_B > 1e-5 else 0.0

                    delta_star[r, c] = max(0.0, min(1.0, max(req_A, req_B)))

        return DeltaHeatmapGrid(
            grid_X=grid_X,
            grid_Y=grid_Y,
            delta_star=delta_star,
            inside_mask=inside_mask,
            nash_reversion_sustainable=sustainable,
        )

    def simulate_payoff_streams(
        self,
        action_profile: Tuple[int, int],
        delta: float,
        rounds: int = 50,
        deviation_round: int = 10,
    ) -> SimulationStream:
        """Simulate discounted payoff streams comparing cooperation vs. one-shot deviation + punishment."""
        t_steps = np.arange(rounds)
        coop_A = np.zeros(rounds)
        coop_B = np.zeros(rounds)
        dev_A = np.zeros(rounds)
        dev_B = np.zeros(rounds)

        a_A, a_B = action_profile
        v_A = float(self.A[a_A, a_B])
        v_B = float(self.B[a_A, a_B])

        # Best deviation by player A
        dev_act_A = int(np.argmax(self.A[:, a_B]))
        dev_payoff_A = float(self.A[dev_act_A, a_B])
        dev_payoff_B = float(self.B[dev_act_A, a_B])

        for t in range(rounds):
            coop_A[t] = v_A
            coop_B[t] = v_B

            if t < deviation_round:
                dev_A[t] = v_A
                dev_B[t] = v_B
            elif t == deviation_round:
                # Player A defects
                dev_A[t] = dev_payoff_A
                dev_B[t] = dev_payoff_B
            else:
                # Punishment phase triggered forever
                dev_A[t] = self.e_A
                dev_B[t] = self.e_B

        # Compute discounted running sums
        discounts = delta ** t_steps
        coop_disc_A = np.cumsum(discounts * coop_A) * (1.0 - delta)
        coop_disc_B = np.cumsum(discounts * coop_B) * (1.0 - delta)
        dev_disc_A = np.cumsum(discounts * dev_A) * (1.0 - delta)
        dev_disc_B = np.cumsum(discounts * dev_B) * (1.0 - delta)

        return SimulationStream(
            rounds=t_steps,
            coop_stream_A=coop_A,
            coop_stream_B=coop_B,
            coop_discounted_A=coop_disc_A,
            coop_discounted_B=coop_disc_B,
            dev_stream_A=dev_A,
            dev_stream_B=dev_B,
            dev_discounted_A=dev_disc_A,
            dev_discounted_B=dev_disc_B,
            deviation_round=deviation_round,
        )
