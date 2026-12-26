"""Unit tests for Module 2A: Infinitely Repeated Game Geometry, Security Bounds, and Folk Theorem Polygon."""

import numpy as np
import pytest
from ridegt.solvers.repeated import (
    compute_pure_minmax,
    compute_mixed_minmax,
    compute_folk_theorem_geometry,
)


def test_minmax_matching_pennies():
    # In zero-sum Matching Pennies, pure and mixed minmax floors are 0.0
    A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B = -A

    mA, mB = compute_pure_minmax(A, B)
    muA, muB, pun_B, pun_A = compute_mixed_minmax(A, B)

    # In pure actions, player achieves 1.0 against fixed choice
    assert mA == 1.0
    assert mB == 1.0

    # In mixed actions, punisher mixes (1/2, 1/2) holding expected payoff to 0.0
    assert np.isclose(muA, 0.0)
    assert np.isclose(muB, 0.0)
    assert muA <= mA
    assert muB <= mB
    assert np.allclose(pun_B, [0.5, 0.5])
    assert np.allclose(pun_A, [0.5, 0.5])


def test_prisoners_dilemma_geometry():
    # Prisoner's Dilemma
    # C, C: (3, 3)
    # C, D: (0, 5)
    # D, C: (5, 0)
    # D, D: (1, 1) - Nash equilibrium and minmax floor
    A = np.array([[3.0, 0.0], [5.0, 1.0]])
    B = np.array([[3.0, 5.0], [0.0, 1.0]])

    geom = compute_folk_theorem_geometry(A, B, stage_nash_payoffs=[(1.0, 1.0)])

    assert np.isclose(geom.security_bounds.mixed_mu_A, 1.0)
    assert np.isclose(geom.security_bounds.mixed_mu_B, 1.0)

    # Cooperative point (3, 3) is strictly in V*
    assert len(geom.individually_rational_vertices) >= 3
    # Check that every vertex of V* satisfies v_i >= 1.0
    for vx, vy in geom.individually_rational_vertices:
        assert vx >= 1.0 - 1e-6
        assert vy >= 1.0 - 1e-6


def test_ride_sharing_domain_stage_game_geometry():
    # 3x3 fare competition game
    A = np.array([
        [120.0, 80.0, 40.0],
        [140.0, 100.0, 60.0],
        [160.0, 110.0, 70.0],
    ])
    B = A.T # Symmetric game

    geom = compute_folk_theorem_geometry(A, B)
    assert geom.security_bounds.mixed_mu_A <= geom.security_bounds.pure_m_A
    assert geom.security_bounds.mixed_mu_B <= geom.security_bounds.pure_m_B
    assert len(geom.feasible_hull_vertices) >= 3
    assert len(geom.individually_rational_vertices) >= 3
