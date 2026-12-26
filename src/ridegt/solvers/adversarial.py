"""Module 6 Solvers: Adversarial Stress-Testing and Multi-Agent Q-Learning Collusion."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


@dataclass
class BiddingRingAttackResult:
    """Outcome of bidding ring attack on ride auction."""
    competitive_revenue: float           # Platform revenue under truthful competitive bidding
    collusive_revenue: float             # Platform revenue under bidding ring coordination
    revenue_loss_percent: float          # Percentage of platform revenue destroyed
    ring_members: List[int]              # Indices of collusive ring members
    optimal_reserve_price: float         # Platform's optimal defense reserve price
    defended_revenue: float              # Platform revenue under reserve price protection


@dataclass
class QLearningCollusionResult:
    """Outcome of multi-agent Q-learning algorithmic pricing simulation."""
    episodes: np.ndarray                 # e = 1 ... E
    average_price_A: np.ndarray          # Moving average price chosen by Fleet A
    average_price_B: np.ndarray          # Moving average price chosen by Fleet B
    q_table_A: np.ndarray                # Final Q-table for Fleet A
    q_table_B: np.ndarray                # Final Q-table for Fleet B
    collusion_index: float               # (p_algo - p_comp) / (p_monopoly - p_comp) in [0, 1]
    reached_tacit_collusion: bool


class AdversarialStressSimulator:
    """Simulates adversarial bidder rings and Q-learning algorithmic tacit collusion."""

    def __init__(self, A_payoffs: np.ndarray, B_payoffs: np.ndarray):
        self.A = A_payoffs
        self.B = B_payoffs
        self.m, self.n = A_payoffs.shape

    @staticmethod
    def simulate_bidding_ring_attack(
        num_riders: int = 10,
        num_cars: int = 3,
        ring_size: int = 5,
        theta_min: float = 10.0,
        theta_max: float = 50.0,
        reserve_price: float = 15.0,
        num_trials: int = 1000,
        seed: int = 42,
    ) -> BiddingRingAttackResult:
        """Simulate a collusive bidding ring attacking a second-price / VCG ride auction.

        Ring mechanism:
          1. Ring members coordinate prior to the auction.
          2. Only the ring member with the highest valuation submits a serious bid.
          3. All other ring members submit shill bids of 0.0 (or minimum allowed).
          4. Platform protects itself by setting a reserve price r.
        """
        rng = np.random.default_rng(seed)
        comp_revs = np.zeros(num_trials)
        coll_revs = np.zeros(num_trials)
        defended_revs = np.zeros(num_trials)

        ring_indices = list(range(ring_size))

        for t in range(num_trials):
            # Sample valuations
            valuations = rng.uniform(theta_min, theta_max, size=num_riders)

            # Case 1: Competitive truthful bidding (VCG / (k+1)-th price)
            sorted_comp = np.sort(valuations)[::-1]
            clearing_p_comp = sorted_comp[num_cars] if num_cars < num_riders else theta_min
            comp_revs[t] = num_cars * clearing_p_comp

            # Case 2: Bidding ring attack
            collusive_bids = np.copy(valuations)
            # Find ring member with highest valuation; all other ring members bid 0.0
            ring_vals = valuations[ring_indices]
            best_ring_idx = ring_indices[int(np.argmax(ring_vals))]
            for idx in ring_indices:
                if idx != best_ring_idx:
                    collusive_bids[idx] = 0.0

            sorted_coll = np.sort(collusive_bids)[::-1]
            clearing_p_coll = sorted_coll[num_cars] if num_cars < num_riders else 0.0
            coll_revs[t] = num_cars * clearing_p_coll

            # Case 3: Defense via reserve price
            defended_clearing = max(reserve_price, clearing_p_coll)
            num_sold = np.sum(sorted_coll[:num_cars] >= reserve_price)
            defended_revs[t] = num_sold * defended_clearing

        mean_comp = float(np.mean(comp_revs))
        mean_coll = float(np.mean(coll_revs))
        mean_def = float(np.mean(defended_revs))
        loss_pct = ((mean_comp - mean_coll) / max(1e-9, mean_comp)) * 100.0

        return BiddingRingAttackResult(
            competitive_revenue=mean_comp,
            collusive_revenue=mean_coll,
            revenue_loss_percent=max(0.0, loss_pct),
            ring_members=ring_indices,
            optimal_reserve_price=reserve_price,
            defended_revenue=mean_def,
        )

    def simulate_q_learning_collusion(
        self,
        episodes: int = 4000,
        alpha: float = 0.15,      # Learning rate
        gamma: float = 0.90,      # Discount factor
        epsilon_decay: float = 0.9992,
        min_epsilon: float = 0.02,
        seed: int = 42,
    ) -> QLearningCollusionResult:
        """Simulate Multi-Agent Q-learning algorithmic pricing (Calvano et al. 2020).

        Agents choose discrete fare actions. State is the previous round's joint action (a_A, a_B).
        Q(s, a) <- (1 - alpha) * Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') ]
        """
        rng = np.random.default_rng(seed)
        num_states = self.m * self.n

        q_A = np.zeros((num_states, self.m), dtype=float)
        q_B = np.zeros((num_states, self.n), dtype=float)

        def state_to_idx(a1: int, a2: int) -> int:
            return a1 * self.n + a2

        history_A = np.zeros(episodes, dtype=float)
        history_B = np.zeros(episodes, dtype=float)

        # Initial state
        curr_a = rng.integers(0, self.m)
        curr_b = rng.integers(0, self.n)
        s = state_to_idx(curr_a, curr_b)
        eps = 1.0

        for ep in range(episodes):
            # Epsilon-greedy action selection
            if rng.random() < eps:
                act_A = rng.integers(0, self.m)
            else:
                act_A = int(np.argmax(q_A[s, :]))

            if rng.random() < eps:
                act_B = rng.integers(0, self.n)
            else:
                act_B = int(np.argmax(q_B[s, :]))

            # Environment rewards from payoff bimatrix
            rew_A = float(self.A[act_A, act_B])
            rew_B = float(self.B[act_A, act_B])

            next_s = state_to_idx(act_A, act_B)

            # Bellman update
            best_future_A = np.max(q_A[next_s, :])
            best_future_B = np.max(q_B[next_s, :])

            q_A[s, act_A] = (1.0 - alpha) * q_A[s, act_A] + alpha * (rew_A + gamma * best_future_A)
            q_B[s, act_B] = (1.0 - alpha) * q_B[s, act_B] + alpha * (rew_B + gamma * best_future_B)

            s = next_s
            history_A[ep] = float(act_A)
            history_B[ep] = float(act_B)

            eps = max(min_epsilon, eps * epsilon_decay)

        # Compute moving average of chosen actions
        window = min(200, episodes // 5)
        tail_A = np.mean(history_A[-window:])
        tail_B = np.mean(history_B[-window:])

        # Collusion index: normalized action rank in [0, 1]
        collusion_idx = float((tail_A + tail_B) / ((self.m - 1) + (self.n - 1)))
        reached_collusion = collusion_idx > 0.60

        return QLearningCollusionResult(
            episodes=np.arange(1, episodes + 1),
            average_price_A=history_A,
            average_price_B=history_B,
            q_table_A=q_A,
            q_table_B=q_B,
            collusion_index=collusion_idx,
            reached_tacit_collusion=reached_collusion,
        )
