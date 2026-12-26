"""Unit tests for Module 6: Adversarial Bidding Rings and Q-Learning Tacit Collusion."""

import numpy as np
import pytest
from ridegt.solvers.adversarial import AdversarialStressSimulator


def test_bidding_ring_destroys_revenue_and_reserve_defends():
    """Verify that a coordinated bidding ring suppresses platform revenue and reserve price defends."""
    res = AdversarialStressSimulator.simulate_bidding_ring_attack(
        num_riders=10,
        num_cars=3,
        ring_size=5,
        theta_min=10.0,
        theta_max=50.0,
        reserve_price=22.0,
        num_trials=500,
        seed=42,
    )

    # Coordinated shill bidding must depress platform revenue
    assert res.collusive_revenue < res.competitive_revenue
    assert res.revenue_loss_percent > 10.0

    # Reserve price defense must recover revenue
    assert res.defended_revenue > res.collusive_revenue


def test_q_learning_policy_update():
    """Verify that multi-agent Q-learning updates Q-tables and runs to completion."""
    A = np.array([[10.0, 2.0], [15.0, 5.0]])
    B = np.array([[10.0, 15.0], [2.0, 5.0]])

    sim = AdversarialStressSimulator(A, B)
    res = sim.simulate_q_learning_collusion(episodes=1000, alpha=0.1, gamma=0.8, seed=42)

    assert len(res.episodes) == 1000
    assert res.q_table_A.shape == (4, 2)
    assert res.q_table_B.shape == (4, 2)
    assert np.any(res.q_table_A > 0.0)
    assert 0.0 <= res.collusion_index <= 1.0
