"""Unit tests for Module 5: Coalitional Game Theory, Core LP, and Exact/Monte-Carlo Shapley Value."""

import numpy as np
import pytest
from ridegt.solvers.coalitional import CarpoolCoalitionSolver


def test_core_lp_feasibility():
    """Verify that Core LP test runs and solves for N = 8 agents."""
    solver = CarpoolCoalitionSolver(num_agents=8, vehicle_capacity=3, solo_fare=20.0, pooled_vehicle_cost=30.0)
    core_res = solver.solve_core_lp()

    assert core_res.num_coalitions_tested == (1 << 8) - 1 # 255 coalitions
    assert core_res.grand_coalition_value > 0.0
    # If Core is non-empty, imputation must sum to v(N)
    if core_res.is_core_non_empty:
        assert core_res.sample_core_imputation is not None
        assert np.isclose(np.sum(core_res.sample_core_imputation), core_res.grand_coalition_value, atol=1e-3)


def test_exact_shapley_efficiency_and_symmetry():
    """Verify Shapley value efficiency axiom: sum phi_i = v(N), and symmetric agents receive equal payoffs."""
    solver = CarpoolCoalitionSolver(num_agents=6, vehicle_capacity=3, solo_fare=20.0, pooled_vehicle_cost=30.0)
    exact_phi, runtime = solver.compute_exact_shapley_value()

    v_N = solver.v(tuple(range(6)))
    # Efficiency axiom: sum phi_i == v(N)
    assert np.isclose(np.sum(exact_phi), v_N, atol=1e-4)

    # Symmetry axiom: identical corridor commuters should receive equal savings
    assert np.isclose(exact_phi[0], exact_phi[1], atol=1e-4)


def test_monte_carlo_shapley_approximation_error():
    """Verify that Monte Carlo permutation estimator approximates exact Shapley within low error."""
    solver = CarpoolCoalitionSolver(num_agents=6, vehicle_capacity=3, solo_fare=20.0, pooled_vehicle_cost=30.0)
    res = solver.compare_exact_and_monte_carlo(num_permutations=2000)

    assert res.exact_shapley is not None
    assert res.max_absolute_error is not None
    # With 2000 permutations on N=6, error should be very small
    assert res.max_absolute_error < 2.0
    assert res.mc_runtime_seconds < 1.0
