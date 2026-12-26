"""Module 3 Solvers: Dynamics and Multi-Agent Learning in Games (Fictitious Play, Regret Matching, MWU)."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


@dataclass
class LearningSimulationResult:
    """Output trajectory of multi-agent learning simulation over T rounds."""
    rounds: np.ndarray                   # t = 1 ... T
    strategy_history_A: np.ndarray       # Empirical marginal probabilities for Player A (T x m)
    strategy_history_B: np.ndarray       # Empirical marginal probabilities for Player B (T x n)
    average_regret_A: np.ndarray         # External regret R_A^t / t decaying as O(1/sqrt(t))
    average_regret_B: np.ndarray         # External regret R_B^t / t decaying as O(1/sqrt(t))
    average_payoff_A: np.ndarray         # Cumulative average payoff for Player A
    average_payoff_B: np.ndarray         # Cumulative average payoff for Player B
    algorithm_name: str
    converged: bool


class MultiAgentLearningSimulator:
    """Simulates N = 2 to 10 adaptive agents playing stage games over T = 5,000 to 20,000 rounds.

    Algorithms:
      1. Fictitious Play (Brown 1951): Best responds to empirical frequency of opponent's past play.
      2. Regret Matching (Hart & Mas-Colell 2000): Selects actions with probabilities proportional to positive cumulative regret.
      3. Multiplicative Weights Update (Freund & Schapire 1999): Exponentiates cumulative payoff vectors.
    """

    def __init__(self, A: np.ndarray, B: np.ndarray):
        self.A = A
        self.B = B
        self.m, self.n = A.shape

    def simulate_fictitious_play(
        self,
        T: int = 5000,
        seed: int = 42,
    ) -> LearningSimulationResult:
        """Simulate Fictitious Play dynamics over T rounds."""
        rng = np.random.default_rng(seed)

        # Action counts
        counts_A = np.zeros(self.m, dtype=float)
        counts_B = np.zeros(self.n, dtype=float)

        # History arrays
        strat_A = np.zeros((T, self.m), dtype=float)
        strat_B = np.zeros((T, self.n), dtype=float)
        cum_payoff_A = 0.0
        cum_payoff_B = 0.0
        avg_payoff_A = np.zeros(T, dtype=float)
        avg_payoff_B = np.zeros(T, dtype=float)

        # Regret tracking
        cum_actions_payoff_A = np.zeros(self.m, dtype=float)
        cum_actions_payoff_B = np.zeros(self.n, dtype=float)
        avg_regret_A = np.zeros(T, dtype=float)
        avg_regret_B = np.zeros(T, dtype=float)

        # Initial play (randomized)
        a_0 = rng.integers(0, self.m)
        b_0 = rng.integers(0, self.n)
        counts_A[a_0] += 1.0
        counts_B[b_0] += 1.0

        curr_a = a_0
        curr_b = b_0

        for t in range(T):
            # Record payoffs
            p_A = float(self.A[curr_a, curr_b])
            p_B = float(self.B[curr_a, curr_b])
            cum_payoff_A += p_A
            cum_payoff_B += p_B
            avg_payoff_A[t] = cum_payoff_A / (t + 1)
            avg_payoff_B[t] = cum_payoff_B / (t + 1)

            # Update regrets: compare payoff of playing action k against opponent's action
            cum_actions_payoff_A += self.A[:, curr_b]
            cum_actions_payoff_B += self.B[curr_a, :]
            best_A = np.max(cum_actions_payoff_A)
            best_B = np.max(cum_actions_payoff_B)
            avg_regret_A[t] = max(0.0, float((best_A - cum_payoff_A) / (t + 1)))
            avg_regret_B[t] = max(0.0, float((best_B - cum_payoff_B) / (t + 1)))

            # Empirical distributions
            strat_A[t, :] = counts_A / (t + 1)
            strat_B[t, :] = counts_B / (t + 1)

            # Next actions: best response to opponent's empirical distribution
            # q_emp = counts_B / sum(counts_B)
            q_emp = strat_B[t, :]
            expected_A = self.A @ q_emp
            next_a = int(np.argmax(expected_A))

            p_emp = strat_A[t, :]
            expected_B = p_emp @ self.B
            next_b = int(np.argmax(expected_B))

            counts_A[next_a] += 1.0
            counts_B[next_b] += 1.0
            curr_a = next_a
            curr_b = next_b

        # Convergence test: change in empirical strategy in final 500 rounds
        delta_tail = np.linalg.norm(strat_A[-1] - strat_A[-min(500, T // 2)])
        converged = delta_tail < 0.05

        return LearningSimulationResult(
            rounds=np.arange(1, T + 1),
            strategy_history_A=strat_A,
            strategy_history_B=strat_B,
            average_regret_A=avg_regret_A,
            average_regret_B=avg_regret_B,
            average_payoff_A=avg_payoff_A,
            average_payoff_B=avg_payoff_B,
            algorithm_name="Fictitious Play",
            converged=converged,
        )

    def simulate_regret_matching(
        self,
        T: int = 5000,
        seed: int = 42,
    ) -> LearningSimulationResult:
        """Simulate Regret Matching dynamics (Hart & Mas-Colell 2000)."""
        rng = np.random.default_rng(seed)

        cum_regret_A = np.zeros(self.m, dtype=float)
        cum_regret_B = np.zeros(self.n, dtype=float)

        counts_A = np.zeros(self.m, dtype=float)
        counts_B = np.zeros(self.n, dtype=float)

        strat_A = np.zeros((T, self.m), dtype=float)
        strat_B = np.zeros((T, self.n), dtype=float)
        cum_payoff_A = 0.0
        cum_payoff_B = 0.0
        avg_payoff_A = np.zeros(T, dtype=float)
        avg_payoff_B = np.zeros(T, dtype=float)
        avg_regret_A = np.zeros(T, dtype=float)
        avg_regret_B = np.zeros(T, dtype=float)

        # Uniform mixed strategy initially
        p_curr = np.ones(self.m) / self.m
        q_curr = np.ones(self.n) / self.n

        for t in range(T):
            curr_a = int(rng.choice(self.m, p=p_curr))
            curr_b = int(rng.choice(self.n, p=q_curr))

            counts_A[curr_a] += 1.0
            counts_B[curr_b] += 1.0

            p_A = float(self.A[curr_a, curr_b])
            p_B = float(self.B[curr_a, curr_b])
            cum_payoff_A += p_A
            cum_payoff_B += p_B
            avg_payoff_A[t] = cum_payoff_A / (t + 1)
            avg_payoff_B[t] = cum_payoff_B / (t + 1)

            # Instantaneous regret: u(k, curr_b) - u(curr_a, curr_b)
            inst_regret_A = self.A[:, curr_b] - p_A
            inst_regret_B = self.B[curr_a, :] - p_B
            cum_regret_A += inst_regret_A
            cum_regret_B += inst_regret_B

            pos_regret_A = np.maximum(0.0, cum_regret_A)
            pos_regret_B = np.maximum(0.0, cum_regret_B)

            avg_regret_A[t] = float(np.max(pos_regret_A) / (t + 1))
            avg_regret_B[t] = float(np.max(pos_regret_B) / (t + 1))

            strat_A[t, :] = counts_A / (t + 1)
            strat_B[t, :] = counts_B / (t + 1)

            # Compute next mixed action proportional to positive regret
            sum_pos_A = np.sum(pos_regret_A)
            if sum_pos_A > 1e-9:
                p_curr = pos_regret_A / sum_pos_A
            else:
                p_curr = np.ones(self.m) / self.m

            sum_pos_B = np.sum(pos_regret_B)
            if sum_pos_B > 1e-9:
                q_curr = pos_regret_B / sum_pos_B
            else:
                q_curr = np.ones(self.n) / self.n

        delta_tail = np.linalg.norm(strat_A[-1] - strat_A[-min(500, T // 2)])
        converged = delta_tail < 0.05

        return LearningSimulationResult(
            rounds=np.arange(1, T + 1),
            strategy_history_A=strat_A,
            strategy_history_B=strat_B,
            average_regret_A=avg_regret_A,
            average_regret_B=avg_regret_B,
            average_payoff_A=avg_payoff_A,
            average_payoff_B=avg_payoff_B,
            algorithm_name="Regret Matching",
            converged=converged,
        )
