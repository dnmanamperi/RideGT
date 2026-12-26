"""Unit tests for Module 1A: IESDS, Support Enumeration, and Zero-Sum LP."""

import numpy as np
import pytest
from ridegt.solvers.matrix import (
    solve_iesds,
    solve_support_enumeration,
    solve_zero_sum_lp,
)


def test_iesds_strictly_dominated_action():
    # 3x3 game where row 2 is strictly dominated by row 0, but row 1 is not dominated by row 0
    A = np.array([
        [10.0, 5.0, 1.0],
        [8.0, 6.0, 2.0],  # Beats row 0 on column 1 and 2
        [0.0, 0.0, -1.0], # Strictly dominated by row 0 and 1
    ])
    B = np.array([
        [2.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    res = solve_iesds(A, B)
    assert 2 not in res.surviving_actions_A
    assert 0 in res.surviving_actions_A
    assert 1 in res.surviving_actions_A
    assert len(res.history) >= 1
    assert res.history[0].player == 0
    assert res.history[0].original_index == 2


def test_matching_pennies_support_enumeration():
    # Matching Pennies: no pure NE, unique mixed NE at (1/2, 1/2), (1/2, 1/2)
    A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B = -A

    eqs = solve_support_enumeration(A, B)
    assert len(eqs) == 1
    eq = eqs[0]
    assert not eq.is_pure
    assert np.allclose(eq.p, [0.5, 0.5])
    assert np.allclose(eq.q, [0.5, 0.5])
    assert np.isclose(eq.payoff_A, 0.0)
    assert np.isclose(eq.payoff_B, 0.0)


def test_rock_paper_scissors_support_enumeration():
    # Rock Paper Scissors (3x3): unique symmetric mixed NE at (1/3, 1/3, 1/3)
    A = np.array([
        [0.0, -1.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0],
    ])
    B = -A

    eqs = solve_support_enumeration(A, B)
    assert len(eqs) == 1
    eq = eqs[0]
    assert np.allclose(eq.p, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    assert np.allclose(eq.q, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    assert np.isclose(eq.payoff_A, 0.0)
    assert np.isclose(eq.payoff_B, 0.0)


def test_battle_of_the_sexes():
    # Battle of the Sexes: 2 pure NEs and 1 mixed NE
    A = np.array([[3.0, 0.0], [0.0, 2.0]])
    B = np.array([[2.0, 0.0], [0.0, 3.0]])

    eqs = solve_support_enumeration(A, B)
    assert len(eqs) == 3
    pure_eqs = [e for e in eqs if e.is_pure]
    mixed_eqs = [e for e in eqs if not e.is_pure]
    assert len(pure_eqs) == 2
    assert len(mixed_eqs) == 1

    # Mixed equilibrium: p = [3/5, 2/5], q = [2/5, 3/5]
    m_eq = mixed_eqs[0]
    assert np.allclose(m_eq.p, [0.6, 0.4])
    assert np.allclose(m_eq.q, [0.4, 0.6])


def test_zero_sum_lp_up_to_10x10():
    # Generate 10x10 antisymmetric game matrix (Value = 0 by skew-symmetry)
    rng = np.random.default_rng(42)
    R = rng.standard_normal((10, 10))
    U = R - R.T
    for i in range(10):
        U[i, i] = 0.0

    res = solve_zero_sum_lp(U)
    assert len(res.strategy_A) == 10
    assert len(res.strategy_B) == 10
    assert np.isclose(np.sum(res.strategy_A), 1.0)
    assert np.isclose(np.sum(res.strategy_B), 1.0)
    assert np.all(res.strategy_A >= -1e-7)
    assert np.all(res.strategy_B >= -1e-7)
    assert np.isclose(res.game_value, 0.0, atol=1e-5)
