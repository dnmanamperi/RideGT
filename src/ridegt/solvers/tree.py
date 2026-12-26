"""Module 1B Solver: Extensive Form Game Tree & Generalized Backward Induction."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from ridegt.domain.models import FleetConfig, MarketParameters
from ridegt.domain.demand import compute_logit_shares, compute_zone_demand, compute_allocated_quantities, compute_fleet_payoffs
from ridegt.solvers.matrix import solve_support_enumeration, NashEquilibrium


@dataclass
class TreeNode:
    """A node in an extensive-form game tree."""
    id: str
    player: Optional[str] = None          # 'P' (Platform), 'R' (Rival), or None (Terminal)
    info_set_id: Optional[str] = None     # Identifier for information set (if non-singleton)
    action_from_parent: Optional[str] = None
    children: Dict[str, TreeNode] = field(default_factory=dict)
    payoffs: Optional[Tuple[float, float]] = None  # (u_P, u_R) at terminal nodes
    depth: int = 0

    @property
    def is_terminal(self) -> bool:
        return self.player is None or len(self.children) == 0


@dataclass
class SPNEProfile:
    """A Subgame Perfect Nash Equilibrium outcome and behavioral strategy profile."""
    equilibrium_path: List[str]                  # Sequence of actions along the equilibrium path
    expected_payoffs: Tuple[float, float]        # Expected (u_P, u_R) at the root
    strategies: Dict[str, Dict[str, float]]      # node_or_infoset_id -> action -> probability


class SurgePricingGameTree:
    """Builds and solves the 3-stage, >=10 terminal node surge pricing tree with imperfect information sets (Figure 1 left).

    Stages:
      Stage 1: Incumbent platform P chooses surge multiplier s in S = {1.0, 1.5, 2.0} (up to 5 levels).
      Stage 2: Rival fleet R observes s and chooses e in {In, Out}.
      Stage 3 (after In): P chooses driver bonus b in {Bonus, None} and R chooses g in {Undercut, Match}
                         without observing b. R's nodes form imperfect information set I_R^s.
      Total terminal nodes: |S| * (1 + 4) = 15 terminal nodes for 3 surge levels (or 25 for 5 levels).
    """

    def __init__(
        self,
        surge_multipliers: List[float] = [1.0, 1.5, 2.0],
        base_fare: float = 20.0,
        base_demand: float = 1200.0,
        entry_cost: float = 800.0,       # F
        bonus_cost: float = 3.0,         # w
        bonus_quality_shift: float = 0.8,# vartheta
        undercut_fraction: float = 0.15, # eta
        platform_cap: float = 1000.0,    # K_P
        rival_cap: float = 800.0,        # K_R
        platform_cost: float = 8.0,      # c_P
        rival_cost: float = 8.0,         # c_R
        params: Optional[MarketParameters] = None,
    ):
        self.surge_multipliers = surge_multipliers
        self.base_fare = base_fare
        self.base_demand = base_demand
        self.entry_cost = entry_cost
        self.bonus_cost = bonus_cost
        self.bonus_quality_shift = bonus_quality_shift
        self.undercut_fraction = undercut_fraction
        self.platform_cap = platform_cap
        self.rival_cap = rival_cap
        self.platform_cost = platform_cost
        self.rival_cost = rival_cost
        self.params = params or MarketParameters(reference_fare=base_fare)

        self.root = self._construct_tree()

    def _compute_terminal_payoffs(self, s: float, e: str, b: Optional[str] = None, g: Optional[str] = None) -> Tuple[float, float]:
        """Compute payoffs according to Equation (5).

        If Out:
          u_P = (p_P - c_P) * min{K_P, M(p_P)}, u_R = 0
        If In:
          p_P = s * p_0
          p_R = (1 - eta * 1{Undercut}) * s * p_0
          theta_P = vartheta * 1{Bonus}, theta_R = 0
          u_P = (p_P - c_P - w * 1{Bonus}) * q_P
          u_R = (p_R - c_R) * q_R - F
        """
        p_P = s * self.base_fare

        if e == "Out":
            m_p = compute_zone_demand(self.base_demand, p_P, self.base_fare, self.params.market_elasticity)
            q_P = min(self.platform_cap, m_p)
            u_P = (p_P - self.platform_cost) * q_P
            return float(u_P), 0.0

        # After In:
        p_R = (1.0 - (self.undercut_fraction if g == "Undercut" else 0.0)) * s * self.base_fare
        theta_P = self.bonus_quality_shift if b == "Bonus" else 0.0
        theta_R = 0.0

        fares = np.array([p_P, p_R], dtype=float)
        qualities = np.array([theta_P, theta_R], dtype=float)
        capacities = np.array([self.platform_cap, self.rival_cap], dtype=float)

        shares = compute_logit_shares(fares, qualities, self.params.price_sensitivity, self.params.reference_fare)
        p_tilde = float(np.sum(shares * fares))
        mz = compute_zone_demand(self.base_demand, p_tilde, self.params.reference_fare, self.params.market_elasticity)

        nominal = shares * mz
        quantities = compute_allocated_quantities(nominal, capacities, self.params.spillover_rate)

        w = self.bonus_cost if b == "Bonus" else 0.0
        u_P = (p_P - self.platform_cost - w) * quantities[0]
        u_R = (p_R - self.rival_cost) * quantities[1] - self.entry_cost

        return float(u_P), float(u_R)

    def _construct_tree(self) -> TreeNode:
        """Construct the game tree with all nodes and information sets."""
        root = TreeNode(id="root", player="P", depth=0)

        for s in self.surge_multipliers:
            s_action = f"s={s:.1f}"
            s_node = TreeNode(id=f"P_{s_action}", player="R", action_from_parent=s_action, depth=1)
            root.children[s_action] = s_node

            # Rival chooses Out
            out_node = TreeNode(
                id=f"R_{s_action}_Out",
                player=None,
                action_from_parent="Out",
                payoffs=self._compute_terminal_payoffs(s, "Out"),
                depth=2,
            )
            s_node.children["Out"] = out_node

            # Rival chooses In -> simultaneous subgame
            # Stage 3: P chooses Bonus / None
            in_node = TreeNode(id=f"R_{s_action}_In", player="P", action_from_parent="In", depth=2)
            s_node.children["In"] = in_node

            info_set_id = f"I_R^{s:.1f}"
            for b in ["Bonus", "None"]:
                b_node = TreeNode(
                    id=f"P_{s_action}_In_{b}",
                    player="R",
                    info_set_id=info_set_id, # Shared information set
                    action_from_parent=b,
                    depth=3,
                )
                in_node.children[b] = b_node

                for g in ["Undercut", "Match"]:
                    term_node = TreeNode(
                        id=f"Term_{s_action}_{b}_{g}",
                        player=None,
                        action_from_parent=g,
                        payoffs=self._compute_terminal_payoffs(s, "In", b=b, g=g),
                        depth=4,
                    )
                    b_node.children[g] = term_node

        return root

    def solve_spne(self) -> List[SPNEProfile]:
        """Solve for Subgame Perfect Nash Equilibrium using Generalized Backward Induction.

        Algorithm (Proposal Section 2.2):
          1. Process subgames from the deepest upwards.
          2. At Stage 3 (imperfect info set I_R^s), construct the 2x2 reduced normal-form game:
             Actions for P: {Bonus, None}
             Actions for R: {Undercut, Match}
             Solve using the Module 1A support enumeration solver.
          3. Fold the subgame by replacing node (s, In) with the equilibrium expected payoff.
          4. At Stage 2, Rival R takes arg max over {In, Out} comparing folded payoff u_R(In) vs. u_R(Out)=0.
          5. At Stage 1, Platform P takes arg max over surge multipliers s in S.
        """
        profiles: List[SPNEProfile] = []

        # For each surge branch s:
        # Solve Stage 3 embedded simultaneous subgame
        surge_branch_solutions = {}

        for s in self.surge_multipliers:
            s_action = f"s={s:.1f}"
            s_node = self.root.children[s_action]
            in_node = s_node.children["In"]
            out_node = s_node.children["Out"]
            payoff_out = out_node.payoffs # (u_P, 0)

            # Build 2x2 matrix for (Bonus/None) x (Undercut/Match)
            p_actions = ["Bonus", "None"]
            r_actions = ["Undercut", "Match"]
            A_matrix = np.zeros((2, 2))
            B_matrix = np.zeros((2, 2))

            for i, b in enumerate(p_actions):
                b_node = in_node.children[b]
                for j, g in enumerate(r_actions):
                    term = b_node.children[g]
                    A_matrix[i, j] = term.payoffs[0]
                    B_matrix[i, j] = term.payoffs[1]

            eqs = solve_support_enumeration(A_matrix, B_matrix)
            # Pick best/principal equilibrium
            eq = eqs[0]
            stage3_p_strat = {p_actions[i]: float(eq.p[i]) for i in range(2)}
            stage3_r_strat = {r_actions[j]: float(eq.q[j]) for j in range(2)}
            folded_payoff_in = (eq.payoff_A, eq.payoff_B)

            # Stage 2: Rival's entry decision
            if folded_payoff_in[1] >= payoff_out[1]: # Entry is profitable or indifferent
                chosen_entry = "In"
                expected_payoff_stage2 = folded_payoff_in
            else:
                chosen_entry = "Out"
                expected_payoff_stage2 = payoff_out

            surge_branch_solutions[s_action] = {
                "chosen_entry": chosen_entry,
                "expected_payoff": expected_payoff_stage2,
                "stage3_p_strat": stage3_p_strat,
                "stage3_r_strat": stage3_r_strat,
            }

        # Stage 1: Platform's surge choice maximizing u_P
        best_surge = None
        best_u_P = -float("inf")
        for s_action, sol in surge_branch_solutions.items():
            u_p = sol["expected_payoff"][0]
            if u_p > best_u_P:
                best_u_P = u_p
                best_surge = s_action

        # Assemble SPNE profile
        eq_branch = surge_branch_solutions[best_surge]
        eq_entry = eq_branch["chosen_entry"]

        path = [best_surge, eq_entry]
        if eq_entry == "In":
            # Add most likely stage 3 actions
            p_act = max(eq_branch["stage3_p_strat"], key=eq_branch["stage3_p_strat"].get)
            r_act = max(eq_branch["stage3_r_strat"], key=eq_branch["stage3_r_strat"].get)
            path.extend([p_act, r_act])

        strategies = {
            "Platform_Stage1": {best_surge: 1.0},
            f"Rival_Stage2_{best_surge}": {eq_entry: 1.0},
            f"Platform_Stage3_{best_surge}": eq_branch["stage3_p_strat"],
            f"Rival_Stage3_{best_surge}": eq_branch["stage3_r_strat"],
        }

        spne = SPNEProfile(
            equilibrium_path=path,
            expected_payoffs=eq_branch["expected_payoff"],
            strategies=strategies,
        )
        return [spne]
