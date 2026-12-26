"""Unit tests for Module 2B: Trigger Strategies, Augmented Stage Game, and Delta* Heatmap."""

import numpy as np
import pytest
from ridegt.solvers.triggers import TriggerStrategySolver


def test_delta_star_prisoners_dilemma_closed_form():
    """Verify closed-form delta* = (d - v) / (d - e) on Prisoner's Dilemma.

    Payoffs:
      C, C = (3, 3) -> v = 3
      D, C = (5, 0) -> d = 5 (defect payoff against C)
      D, D = (1, 1) -> e = 1 (punishment / Nash reversion)
    Closed-form delta* = (5 - 3) / (5 - 1) = 2 / 4 = 0.5.
    """
    A = np.array([[3.0, 0.0], [5.0, 1.0]])
    B = np.array([[3.0, 5.0], [0.0, 1.0]])

    solver = TriggerStrategySolver(A, B, punishment_e=(1.0, 1.0))

    # Cooperation profile (C, C) is (0, 0)
    delta_star = solver.compute_delta_star_pure((0, 0))
    assert np.isclose(delta_star, 0.5)


def test_augmented_stage_game_incentive_compatibility():
    """Verify that when delta >= delta*, cooperation profile (0, 0) is a Nash equilibrium of U_tilde."""
    A = np.array([[3.0, 0.0], [5.0, 1.0]])
    B = np.array([[3.0, 5.0], [0.0, 1.0]])
    solver = TriggerStrategySolver(A, B, punishment_e=(1.0, 1.0))

    cycle = solver.build_k_step_cycle((3.0, 3.0), max_K=1)

    # For delta = 0.6 >= delta* = 0.5, (0, 0) should be self-enforcing
    aug = solver.compute_augmented_stage_game(cycle, phase_k=0, delta=0.6)
    # Check Player A's incentive: U_tilde_A[0, 0] >= U_tilde_A[1, 0]
    assert aug.U_tilde_A[0, 0] >= aug.U_tilde_A[1, 0] - 1e-6
    assert aug.U_tilde_B[0, 0] >= aug.U_tilde_B[0, 1] - 1e-6

    # For delta = 0.3 < delta* = 0.5, cooperation should fail
    aug_fail = solver.compute_augmented_stage_game(cycle, phase_k=0, delta=0.3)
    assert aug_fail.U_tilde_A[1, 0] > aug_fail.U_tilde_A[0, 0] + 1e-4


def test_delta_star_heatmap_grid_scale():
    """Verify 50x50 grid generation and masking over Folk Theorem polygon."""
    A = np.array([[3.0, 0.0], [5.0, 1.0]])
    B = np.array([[3.0, 5.0], [0.0, 1.0]])
    solver = TriggerStrategySolver(A, B, punishment_e=(1.0, 1.0))

    folk_poly = np.array([
        [1.0, 1.0],
        [5.0, 0.0],
        [3.0, 3.0],
        [0.0, 5.0],
    ])

    grid = solver.generate_delta_star_heatmap(folk_poly, grid_size=50)
    assert grid.delta_star.shape == (50, 50)
    assert grid.inside_mask.shape == (50, 50)
    # Must contain valid delta* values inside the polygon
    valid_deltas = grid.delta_star[grid.inside_mask]
    assert len(valid_deltas) > 0
    assert np.all(valid_deltas >= 0.0)
    assert np.all(valid_deltas <= 1.0)
