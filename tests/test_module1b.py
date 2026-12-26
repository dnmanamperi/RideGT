"""Unit tests for Module 1B: Extensive Form Game Tree and Generalized Backward Induction."""

import pytest
from ridegt.solvers.tree import SurgePricingGameTree, TreeNode, SPNEProfile


def test_tree_structure_and_terminal_counts():
    # 3 surge multipliers: s = 1.0, 1.5, 2.0
    # Each surge branch has:
    # - 1 terminal node (Out)
    # - 4 terminal nodes (In -> {Bonus, None} x {Undercut, Match})
    # Total = 3 * 5 = 15 terminal nodes (Scale requirement >= 10)
    game = SurgePricingGameTree(surge_multipliers=[1.0, 1.5, 2.0])
    assert len(game.root.children) == 3

    total_terminal = 0
    def count_terminals(node: TreeNode) -> int:
        if node.is_terminal:
            return 1
        return sum(count_terminals(child) for child in node.children.values())

    total_terminal = count_terminals(game.root)
    assert total_terminal == 15


def test_imperfect_information_set_definition():
    game = SurgePricingGameTree(surge_multipliers=[1.0, 1.5, 2.0])
    # For each surge level, Rival has an imperfect information set over P's bonus choice
    for s_action in ["s=1.0", "s=1.5", "s=2.0"]:
        s_node = game.root.children[s_action]
        in_node = s_node.children["In"]
        bonus_node = in_node.children["Bonus"]
        none_node = in_node.children["None"]
        assert bonus_node.info_set_id == none_node.info_set_id
        assert bonus_node.info_set_id is not None


def test_spne_backward_induction():
    # If entry cost is extremely high, Rival will always choose Out
    high_entry_game = SurgePricingGameTree(
        surge_multipliers=[1.0, 1.5, 2.0],
        entry_cost=100000.0, # Impossible entry cost
    )
    spne_high = high_entry_game.solve_spne()[0]
    assert spne_high.equilibrium_path[1] == "Out"
    assert spne_high.expected_payoffs[1] == 0.0

    # If entry cost is zero, Rival will choose In
    free_entry_game = SurgePricingGameTree(
        surge_multipliers=[1.0, 1.5, 2.0],
        entry_cost=0.0,
    )
    spne_free = free_entry_game.solve_spne()[0]
    assert spne_free.equilibrium_path[1] == "In"
    assert spne_free.expected_payoffs[1] > 0.0
