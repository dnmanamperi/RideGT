"""Unit tests for Module 4: Bayesian BNE, VCG Mechanism, and Pigouvian Tolls."""

import numpy as np
import pytest
from ridegt.domain.network import UrbanRoadNetwork
from ridegt.solvers.bayesian import BayesianMechanismSolver


def test_vcg_truthfulness_dsic():
    """Verify that reporting true type maximizes utility in VCG auction."""
    solver = BayesianMechanismSolver(num_riders=6, num_cars=2, theta_min=10.0, theta_max=50.0)
    true_theta = 35.0
    other_types = np.array([42.0, 28.0, 20.0, 15.0, 12.0])

    misreports, utilities = solver.evaluate_dsic_misreport_grid(
        agent_idx=1,
        true_theta=true_theta,
        other_types=other_types,
        num_grid_points=40,
    )

    max_util = np.max(utilities)
    # Utility at truthfulness must achieve maximum utility
    truth_idx = np.argmin(np.abs(misreports - true_theta))
    assert np.isclose(utilities[truth_idx], max_util, atol=1e-5)


def test_bne_simulation_revenue():
    solver = BayesianMechanismSolver(num_riders=8, num_cars=3, theta_min=10.0, theta_max=40.0)
    res = solver.simulate_bne_pay_as_bid(num_draws=1000, seed=42)

    assert res.types_draws.shape == (1000, 8)
    assert res.bids.shape == (1000, 8)
    # Average platform revenue must be positive and bounded by welfare
    assert res.average_platform_revenue > 0.0
    assert res.average_platform_revenue <= res.average_social_welfare


def test_pigouvian_tolls_eliminate_poa():
    net = UrbanRoadNetwork()
    res = BayesianMechanismSolver.compute_pigouvian_tolls(net, demand=2500.0)

    assert res.original_poa >= 1.0
    # Pigouvian tolls align selfish routing with social optimum
    assert np.isclose(res.tolled_poa, 1.0)
    assert len(res.tolls) == net.num_links
    assert np.all(res.tolls >= 0.0)
