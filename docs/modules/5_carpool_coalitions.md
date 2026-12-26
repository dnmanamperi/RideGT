# Module 5: Cooperative Game Theory: Carpooling Coalitions & Shapley Values

## 1. Theoretical Grounding
Module 5 shifts from non-cooperative games to cooperative game theory with transferable utility (TU-games), examining how cost savings from passenger carpooling can be fairly distributed among participants.

A cooperative carpool game is defined as $(N, v)$, where:
- $N = \{1, 2, \dots, n\}$ is the finite set of commuters traveling from distinct origin locations to a common destination (e.g., Downtown tech campus).
- $v(S)$ is the characteristic function measuring the total travel cost saved when subset of commuters $S \subseteq N$ shares a single ride instead of driving solo:
  $$v(S) = \sum_{i \in S} \text{Cost}(\{i\}) - \text{SharedCost}(S)$$
  The game satisfies superadditivity: $v(S \cup T) \ge v(S) + v(T)$ for $S \cap T = \emptyset$.

### Solution Concepts
1. **The Core:** The set of cost allocations $\mathbf{x} \in \mathbb{R}^n$ such that no sub-coalition $S \subset N$ has an incentive to break away:
   $$\sum_{i \in N} x_i = v(N) \quad \text{(Efficiency)}, \qquad \sum_{i \in S} x_i \ge v(S) \quad \forall S \subseteq N \quad \text{(Coalitional Rationality)}$$
   Verified computationally by solving a linear feasibility program.
2. **The Shapley Value ($\phi_i$):** The unique axiomatic cost-sharing allocation satisfying Efficiency, Symmetry, Linearity, and Null Player axioms:
   $$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|! (|N| - |S| - 1)!}{|N|!} [v(S \cup \{i\}) - v(S)]$$
   Computed via exact permutation enumeration for $N \le 8$ or uniform Monte Carlo random permutations for larger fleets.

---

## 2. Concrete Numerical Example

Consider 3 commuters sharing a ride with solo costs:
- Solo driving costs: $C_1 = \$20$, $C_2 = \$25$, $C_3 = \$30$. Total solo cost $= \$75$.
- Carpool routing costs:
  - Pairwise: $C(\{1, 2\}) = \$32$, $C(\{1, 3\}) = \$36$, $C(\{2, 3\}) = \$40$.
  - Grand Coalition of 3: $C(\{1, 2, 3\}) = \$45$.
- Characteristic Function (Savings $v(S)$):
  - $v(\{1\}) = v(\{2\}) = v(\{3\}) = \$0$
  - $v(\{1, 2\}) = (20 + 25) - 32 = \$13$
  - $v(\{1, 3\}) = (20 + 30) - 36 = \$14$
  - $v(\{2, 3\}) = (25 + 30) - 40 = \$15$
  - $v(\{1, 2, 3\}) = (20 + 25 + 30) - 45 = \$30$
- **Shapley Value Allocation of \$30 Savings:**
  $$\phi_1 = \$9.33, \quad \phi_2 = \$9.83, \quad \phi_3 = \$10.83$$
- Net individual travel payments:
  - Commuter 1 pays: $20 - 9.33 = \$10.67$
  - Commuter 2 pays: $25 - 9.83 = \$15.17$
  - Commuter 3 pays: $30 - 10.83 = \$19.17$
  - Total payment $= 10.67 + 15.17 + 19.17 = \$45.00$ (efficient and stable against defection).

---

## 3. How to Use in the App

1. Select **Module 5: Carpool Coalitions** from the sidebar.
2. **Set Commuter Coalition Size:** Use the number input to select $N \in [3, 6]$ commuters.
3. **Core Stability Indicator:** Check the Core status banner confirming whether the grand coalition savings vector has an empty or non-empty Core.
4. **Shapley Value Bar Chart:** View the fair savings distribution across commuters and compare solo driving costs against net carpool contributions.
