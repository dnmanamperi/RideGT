"""Module 1A Solvers: LP-based IESDS, Support Enumeration, and Zero-Sum LP."""

from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import linprog
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class IESDSStep:
    """Record of a single action elimination step in IESDS."""
    player: int             # 0 for Player A, 1 for Player B
    action_index: int       # Index of eliminated action in current surviving set
    original_index: int     # Index in original matrix
    dominated_by: str       # Description or weights of mixed strategy that dominated it
    epsilon: float          # Strict dominance margin


@dataclass
class IESDSResult:
    """Result of Iterated Elimination of Strictly Dominated Strategies."""
    reduced_A: np.ndarray           # Surviving payoff matrix for Player A
    reduced_B: np.ndarray           # Surviving payoff matrix for Player B
    surviving_actions_A: List[int]  # Original action indices surviving for Player A
    surviving_actions_B: List[int]  # Original action indices surviving for Player B
    history: List[IESDSStep]        # Step-by-step audit log of deletions


@dataclass
class NashEquilibrium:
    """A pure or mixed strategy Nash equilibrium."""
    p: np.ndarray           # Probability distribution over Player A's original actions
    q: np.ndarray           # Probability distribution over Player B's original actions
    payoff_A: float         # Expected payoff for Player A
    payoff_B: float         # Expected payoff for Player B
    is_pure: bool           # True if supports have size 1
    support_A: List[int]    # Active action indices for Player A
    support_B: List[int]    # Active action indices for Player B


@dataclass
class ZeroSumResult:
    """Result of solving a 2-player zero-sum game via Linear Programming."""
    strategy_A: np.ndarray  # Optimal minimax mixed strategy for Player A
    strategy_B: np.ndarray  # Optimal minimax mixed strategy for Player B
    game_value: float       # Value of the game v*


# =========================================================================
# 1. LP-based Iterated Elimination of Strictly Dominated Strategies (IESDS)
# =========================================================================

def _check_strict_dominance_lp(
    payoff_matrix: np.ndarray,
    action_idx: int,
    tol: float = 1e-7,
) -> Tuple[bool, Optional[np.ndarray], float]:
    """Check if action `action_idx` is strictly dominated by any mixed strategy over remaining actions.

    LP Formulation (Section 2.1):
      max_{sigma, eps} eps
      s.t.
        sum_{r != k} sigma_r * U[r, l] >= U[k, l] + eps   for all l
        sum_{r != k} sigma_r = 1
        sigma_r >= 0, eps >= 0
    """
    m, n = payoff_matrix.shape
    if m <= 1:
        return False, None, 0.0

    other_actions = [r for r in range(m) if r != action_idx]
    k_others = len(other_actions)

    # Decision variables: [sigma_0, ..., sigma_{k-1}, eps] -> length k_others + 1
    # Objective: maximize eps  <=>  minimize -eps
    c = np.zeros(k_others + 1)
    c[-1] = -1.0

    # Constraints: sum_{r != k} sigma_r * U[r, l] - eps >= U[k, l]
    # In standard form: - sum_{r != k} sigma_r * U[r, l] + eps <= - U[k, l]
    A_ub = np.zeros((n, k_others + 1))
    b_ub = np.zeros(n)
    for l in range(n):
        for idx, r in enumerate(other_actions):
            A_ub[l, idx] = -payoff_matrix[r, l]
        A_ub[l, -1] = 1.0
        b_ub[l] = -payoff_matrix[action_idx, l]

    # Equality constraint: sum_{r != k} sigma_r = 1
    A_eq = np.zeros((1, k_others + 1))
    A_eq[0, :k_others] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, 1.0) for _ in range(k_others)] + [(0.0, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success:
        eps_opt = -res.fun
        if eps_opt > tol:
            weights = np.zeros(m)
            for idx, r in enumerate(other_actions):
                weights[r] = res.x[idx]
            return True, weights, float(eps_opt)

    return False, None, 0.0


def solve_iesds(A: np.ndarray, B: np.ndarray) -> IESDSResult:
    """Perform iterated elimination of strictly dominated strategies for a bimatrix game (A, B)."""
    curr_A = np.copy(A)
    curr_B = np.copy(B)
    surv_A = list(range(A.shape[0]))
    surv_B = list(range(A.shape[1]))
    history: List[IESDSStep] = []

    changed = True
    while changed:
        changed = False

        # Check Player A's actions (rows)
        for i in range(curr_A.shape[0]):
            is_dom, weights, eps = _check_strict_dominance_lp(curr_A, i)
            if is_dom:
                orig_idx = surv_A[i]
                weights_desc = f"mixed strategy over surviving actions with margin {eps:.4f}"
                history.append(IESDSStep(player=0, action_index=i, original_index=orig_idx, dominated_by=weights_desc, epsilon=eps))
                curr_A = np.delete(curr_A, i, axis=0)
                curr_B = np.delete(curr_B, i, axis=0)
                surv_A.pop(i)
                changed = True
                break

        if changed:
            continue

        # Check Player B's actions (columns) -> transpose for player B
        for j in range(curr_B.shape[1]):
            is_dom, weights, eps = _check_strict_dominance_lp(curr_B.T, j)
            if is_dom:
                orig_idx = surv_B[j]
                weights_desc = f"mixed strategy over surviving actions with margin {eps:.4f}"
                history.append(IESDSStep(player=1, action_index=j, original_index=orig_idx, dominated_by=weights_desc, epsilon=eps))
                curr_A = np.delete(curr_A, j, axis=1)
                curr_B = np.delete(curr_B, j, axis=1)
                surv_B.pop(j)
                changed = True
                break

    return IESDSResult(
        reduced_A=curr_A,
        reduced_B=curr_B,
        surviving_actions_A=surv_A,
        surviving_actions_B=surv_B,
        history=history,
    )


# =========================================================================
# 2. Support Enumeration Solver
# =========================================================================

def solve_support_enumeration(A: np.ndarray, B: np.ndarray, tol: float = 1e-7) -> List[NashEquilibrium]:
    """Find all pure and mixed Nash equilibria of a bimatrix game using Support Enumeration.

    Implements Equation (3):
      sum_{l in S_B} y_l * U_A[k, l] = v_A   for all k in S_A
      sum_{k in S_A} x_k * U_B[k, l] = v_B   for all l in S_B
      sum_k x_k = 1, sum_l y_l = 1
    """
    m, n = A.shape
    equilibria: List[NashEquilibrium] = []
    seen_profiles: List[Tuple[np.ndarray, np.ndarray]] = []

    # Iterate over equal support sizes k in 1 ... min(m, n)
    max_k = min(m, n)
    for k in range(1, max_k + 1):
        for supp_A in itertools.combinations(range(m), k):
            for supp_B in itertools.combinations(range(n), k):
                # Solve for y (Player B's mixture):
                # For all i, j in S_A: sum_{l in S_B} y_l * (A[i, l] - A[j, l]) = 0
                # sum_{l in S_B} y_l = 1
                k_size = len(supp_A)
                if k_size == 1:
                    # Pure strategy candidate
                    i = supp_A[0]
                    j = supp_B[0]
                    # Check best response conditions
                    if np.all(A[:, j] <= A[i, j] + tol) and np.all(B[i, :] <= B[i, j] + tol):
                        p = np.zeros(m)
                        q = np.zeros(n)
                        p[i] = 1.0
                        q[j] = 1.0
                        eq = NashEquilibrium(
                            p=p, q=q,
                            payoff_A=float(A[i, j]),
                            payoff_B=float(B[i, j]),
                            is_pure=True,
                            support_A=list(supp_A),
                            support_B=list(supp_B),
                        )
                        equilibria.append(eq)
                    continue

                # Mixed support (k >= 2)
                # Linear system for y (size k):
                # Rows 0 to k-2: A[supp_A[r], l] - A[supp_A[r+1], l] = 0
                # Row k-1: sum y_l = 1
                M_A = np.zeros((k_size, k_size))
                rhs_A = np.zeros(k_size)
                for r in range(k_size - 1):
                    row_curr = supp_A[r]
                    row_next = supp_A[r + 1]
                    for c_idx, l in enumerate(supp_B):
                        M_A[r, c_idx] = A[row_curr, l] - A[row_next, l]
                M_A[k_size - 1, :] = 1.0
                rhs_A[k_size - 1] = 1.0

                try:
                    y_supp = np.linalg.solve(M_A, rhs_A)
                except np.linalg.LinAlgError:
                    continue

                if np.any(y_supp < -tol) or np.any(y_supp < 0.0):
                    continue
                y_supp = np.maximum(0.0, y_supp)
                if abs(np.sum(y_supp) - 1.0) > 1e-4:
                    continue
                y_supp /= np.sum(y_supp)

                # Linear system for x (Player A's mixture):
                M_B = np.zeros((k_size, k_size))
                rhs_B = np.zeros(k_size)
                for r in range(k_size - 1):
                    col_curr = supp_B[r]
                    col_next = supp_B[r + 1]
                    for r_idx, r_row in enumerate(supp_A):
                        M_B[r, r_idx] = B[r_row, col_curr] - B[r_row, col_next]
                M_B[k_size - 1, :] = 1.0
                rhs_B[k_size - 1] = 1.0

                try:
                    x_supp = np.linalg.solve(M_B, rhs_B)
                except np.linalg.LinAlgError:
                    continue

                if np.any(x_supp < -tol) or np.any(x_supp < 0.0):
                    continue
                x_supp = np.maximum(0.0, x_supp)
                if abs(np.sum(x_supp) - 1.0) > 1e-4:
                    continue
                x_supp /= np.sum(x_supp)

                # Full vectors
                p = np.zeros(m)
                q = np.zeros(n)
                for idx, r_row in enumerate(supp_A):
                    p[r_row] = x_supp[idx]
                for idx, c_col in enumerate(supp_B):
                    q[c_col] = y_supp[idx]

                # Check rationality outside support
                payoff_A_supp = float(A[supp_A[0], :] @ q)
                payoff_B_supp = float(p @ B[:, supp_B[0]])

                all_payoffs_A = A @ q
                all_payoffs_B = p @ B

                if np.all(all_payoffs_A <= payoff_A_supp + tol) and np.all(all_payoffs_B <= payoff_B_supp + tol):
                    # Duplicate check
                    is_duplicate = False
                    for prev_p, prev_q in seen_profiles:
                        if np.allclose(p, prev_p, atol=1e-4) and np.allclose(q, prev_q, atol=1e-4):
                            is_duplicate = True
                            break
                    if not is_duplicate:
                        seen_profiles.append((p, q))
                        equilibria.append(
                            NashEquilibrium(
                                p=p, q=q,
                                payoff_A=payoff_A_supp,
                                payoff_B=payoff_B_supp,
                                is_pure=False,
                                support_A=list(supp_A),
                                support_B=list(supp_B),
                            )
                        )

    return equilibria


# =========================================================================
# 3. Zero-Sum LP Solver (Supports up to 10 x 10)
# =========================================================================

def solve_zero_sum_lp(U: np.ndarray) -> ZeroSumResult:
    """Solve zero-sum game with payoff matrix U (Player A maximizes U, Player B minimizes U).

    Implements Equation (4):
      max_{x, v} v
      s.t. sum_k x_k * U[k, l] >= v   for all l = 1...n
           sum_k x_k = 1
           x >= 0
    """
    m, n = U.shape

    # Decision vector: [x_0, ..., x_{m-1}, v] of length m + 1
    # Objective: maximize v <=> minimize -v
    c = np.zeros(m + 1)
    c[-1] = -1.0

    # Constraints: sum_k x_k * U[k, l] - v >= 0  <=>  - sum_k x_k * U[k, l] + v <= 0
    A_ub = np.zeros((n, m + 1))
    b_ub = np.zeros(n)
    for l in range(n):
        A_ub[l, :m] = -U[:, l]
        A_ub[l, -1] = 1.0

    # Equality: sum_k x_k = 1
    A_eq = np.zeros((1, m + 1))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, 1.0) for _ in range(m)] + [(None, None)]

    res_A = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res_A.success:
        raise RuntimeError(f"Zero-sum LP solver failed: {res_A.message}")

    strategy_A = res_A.x[:m]
    game_value = res_A.x[-1]

    # Solve dual for Player B (minimizing max payoff)
    # min_{y, w} w  s.t. sum_l y_l * U[k, l] <= w
    c_B = np.zeros(n + 1)
    c_B[-1] = 1.0

    A_ub_B = np.zeros((m, n + 1))
    b_ub_B = np.zeros(m)
    for k in range(m):
        A_ub_B[k, :n] = U[k, :]
        A_ub_B[k, -1] = -1.0

    A_eq_B = np.zeros((1, n + 1))
    A_eq_B[0, :n] = 1.0
    b_eq_B = np.array([1.0])

    bounds_B = [(0.0, 1.0) for _ in range(n)] + [(None, None)]

    res_B = linprog(c_B, A_ub=A_ub_B, b_ub=b_ub_B, A_eq=A_eq_B, b_eq=b_eq_B, bounds=bounds_B, method="highs")
    if not res_B.success:
        raise RuntimeError(f"Zero-sum Dual LP solver failed: {res_B.message}")

    strategy_B = res_B.x[:n]

    return ZeroSumResult(
        strategy_A=strategy_A,
        strategy_B=strategy_B,
        game_value=float(game_value),
    )
