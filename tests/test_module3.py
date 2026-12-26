"""Unit tests for Module 3: Multi-Agent Learning Dynamics (Fictitious Play and Regret Matching)."""

import numpy as np
import pytest
from ridegt.solvers.learning import MultiAgentLearningSimulator


def test_fictitious_play_matching_pennies_convergence():
    # Matching pennies mixed NE is (0.5, 0.5)
    A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B = -A

    sim = MultiAgentLearningSimulator(A, B)
    res = sim.simulate_fictitious_play(T=5000, seed=42)

    assert len(res.rounds) == 5000
    # Long-run empirical frequency approaches NE (0.5, 0.5) within tolerance
    p_final = res.strategy_history_A[-1]
    q_final = res.strategy_history_B[-1]
    assert np.isclose(p_final[0], 0.5, atol=0.08)
    assert np.isclose(q_final[0], 0.5, atol=0.08)

    # Regret decays towards 0
    assert res.average_regret_A[-1] < 0.05
    assert res.average_regret_B[-1] < 0.05


def test_regret_matching_external_regret_decay():
    # Rock-Paper-Scissors
    A = np.array([
        [0.0, -1.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0],
    ])
    B = -A

    sim = MultiAgentLearningSimulator(A, B)
    res = sim.simulate_regret_matching(T=5000, seed=42)

    assert len(res.rounds) == 5000
    # Regret matching guarantees average external regret -> 0 at O(1/sqrt(T))
    assert res.average_regret_A[-1] < 0.08
    assert res.average_regret_B[-1] < 0.08
