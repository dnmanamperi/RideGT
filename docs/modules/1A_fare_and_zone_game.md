# Module 1A: Strategic Pricing & Spatial Zone Allocation Game

## 1. Theoretical Grounding
Module 1A models static duopoly competition between two rival ride-hailing platforms (e.g., Fleet A: Uber vs. Fleet B: Waymo) choosing fare levels and spatial fleet concentration zones simultaneously.

The model is formulated as a finite normal-form bimatrix game:
$$G = \langle \mathcal{N}, (A_i)_{i \in \mathcal{N}}, (u_i)_{i \in \mathcal{N}} \rangle$$
where:
- $\mathcal{N} = \{A, B\}$ are the two competing fleets.
- $A_i = \mathcal{Z} \times \mathcal{F}_i$ is the action space: choosing an operating zone $z \in \{\text{Downtown}, \text{Airport}, \text{Suburb}\}$ and a fare $f_i \in \{18.0, 22.0, 26.0\}$.
- $u_i(a_i, a_{-i})$ is fleet $i$'s net profit.

### Market Demand & Cost Structure
The realized demand in zone $z$ is governed by a price-elastic logit choice model:
$$q_i(z, f_i, f_{-i}) = D_z \cdot \frac{\exp(-\lambda f_i)}{\exp(-\lambda f_i) + \exp(-\lambda f_{-i}) + \exp(-\lambda f_0)}$$
where $f_0$ is the outside option (public transit) and $\lambda$ is commuter price sensitivity.
The profit is:
$$u_i(a_i, a_{-i}) = \min\left(q_i, K_i\right) \cdot (f_i - c_i) - F_i \cdot K_i$$
where $K_i$ is vehicle fleet capacity, $c_i$ is per-ride marginal operational cost, and $F_i$ is fixed vehicle capitalization cost.

### Core Solution Concepts
1. **Iterated Elimination of Strictly Dominated Strategies (IESDS):**
   An action $a_i$ is strictly dominated if there exists a mixed strategy $\sigma_i \in \Delta(A_i)$ such that:
   $$\sum_{a_i' \in A_i} \sigma_i(a_i') u_i(a_i', a_{-i}) > u_i(a_i, a_{-i}) + \varepsilon, \quad \forall a_{-i} \in A_{-i}$$
   Dominance is verified via Phase I Linear Programming.
2. **Support Enumeration:**
   Tests all combinatorial pairs of supports $(S_A, S_B)$ with $|S_A| = |S_B| = k$. For each support, solves indifference equations:
   $$u_A(a, \sigma_B) = v_A, \quad \forall a \in S_A \quad \text{and} \quad u_B(\sigma_A, b) = v_B, \quad \forall b \in S_B$$
3. **Zero-Sum Minimax Formulation:**
   When platforms compete strictly for market share:
   $$\max_{p \in \Delta(A_A)} \min_{q \in \Delta(A_B)} p^T (u_A - u_B) q$$
   Solved exactly using dual Linear Programming.

---

## 2. Concrete Numerical Example

Consider a $2 \times 2$ fare pricing subgame in the Downtown zone with base demand $D = 1000$:

| Fleet A \ Fleet B | Low Fare ($20) | High Fare ($26) |
| :--- | :---: | :---: |
| **Low Fare ($20)** | ($3,200, $3,200) | ($4,600, $1,800) |
| **High Fare ($26)** | ($1,800, $4,600) | ($3,900, $3,900) |

- If Fleet B plays High, Fleet A prefers Low ($4,600 > $3,900).
- If Fleet B plays Low, Fleet A prefers Low ($3,200 > $1,800).
- Playing Low is a **strictly dominant strategy** for both fleets.
- **Nash Equilibrium:** Both choose Low Fare ($20), earning ($3,200, $3,200) despite mutual cooperation yielding higher profits ($3,900).

---

## 3. How to Use in the App

1. Navigate to **Module 1A: Fare & Zone Game** from the sidebar.
2. **Inspect the Payoff Bimatrix:** View the calculated payoff table $(u_A, u_B)$ for current market and fleet configurations.
3. **Step through IESDS:** Expand the *IESDS Elimination Trace* tab to watch strictly dominated actions get iteratively pruned.
4. **View Nash Equilibria:** Check pure strategy Nash equilibria (green highlights) or mixed strategy probabilities.
5. **Continuous Payoff Envelopes:** Drag the rival mixed strategy slider $q \in [0, 1]$ to see the 2D payoff curves for Fleet A's actions and identify the upper envelope best response.
