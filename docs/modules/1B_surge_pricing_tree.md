# Module 1B: Sequential Dynamic Pricing & Asymmetric Information

## 1. Theoretical Grounding
Module 1B models dynamic sequential pricing in extensive form, capturing how platforms respond dynamically to uncertain environmental shocks (e.g., sudden rainstorms or peak commuter surges) under asymmetric or imperfect information.

### 3-Stage Extensive Form Game Tree
1. **Stage 1 (Platform Leader Move):** Platform Leader (Fleet A) commits to a baseline surge pricing policy:
   $$a_1 \in \{\text{Low Surge } (1.2\times), \text{High Surge } (1.8\times)\}$$
2. **Stage 2 (Move of Nature):** Nature reveals weather state $\theta \in \{\text{Clear}, \text{Rain}\}$ with known prior probability distribution:
   $$P(\theta = \text{Rain}) = p, \quad P(\theta = \text{Clear}) = 1 - p$$
   Rain multiplies base commuter trip demand by factor $\gamma_{\text{rain}} > 1$.
3. **Stage 3 (Platform Follower Move):** Platform Follower (Fleet B) observes Fleet A's pricing decision but faces an **imperfect information set** regarding Nature's exact real-time demand realization before choosing its competitive pricing response:
   $$a_2 \in \{\text{Match Baseline}, \text{Aggressive Undercut}\}$$

### Solution Concept: Subgame Perfect Nash Equilibrium (SPNE)
The game is solved by **backward induction**:
1. Follower calculates expected payoffs across information sets by taking expectations over Nature's probabilities:
   $$\mathbb{E}[u_B(a_1, a_2)] = p \cdot u_B(a_1, \text{Rain}, a_2) + (1-p) \cdot u_B(a_1, \text{Clear}, a_2)$$
2. Follower identifies optimal action $a_2^*(a_1) = \arg\max_{a_2} \mathbb{E}[u_B(a_1, a_2)]$.
3. Leader anticipates Follower's best response and solves the Stage 1 optimization:
   $$a_1^* = \arg\max_{a_1} \mathbb{E}[u_A(a_1, a_2^*(a_1))]$$

---

## 2. Concrete Numerical Example

- **Prior Probability of Rain:** $p = 0.40$, Clear: $1-p = 0.60$.
- **Leader Action:** Choose High Surge ($1.8\times$).
- **Follower Payoffs under High Surge:**
  - If Follower plays **Match**:
    - Under Rain: earns \$7,000
    - Under Clear: earns \$3,500
    - Expected Payoff $= 0.40(7000) + 0.60(3500) = 2800 + 2100 = \$4,900$
  - If Follower plays **Undercut**:
    - Under Rain: earns \$8,200
    - Under Clear: earns \$2,200
    - Expected Payoff $= 0.40(8200) + 0.60(2200) = 3280 + 1320 = \$4,600$
- **Follower's Optimal Decision:** Match Surge (\$4,900 > \$4,600).
- Backward induction rolls this expected payoff up to Stage 1 to determine Fleet A's optimal opening move.

---

## 3. How to Use in the App

1. Open **Module 1B: Surge Pricing Tree** from the sidebar.
2. **Set Weather Shock Prior:** Use the slider in the sidebar or page to adjust the probability of bad weather $P(\text{Rain}) \in [0, 1]$.
3. **Inspect the Game Tree Diagram:** Examine the generated extensive form tree showing decision nodes, Nature nodes, and dashed connectors denoting imperfect information sets.
4. **Review SPNE Path:** The dashboard highlights the equilibrium path in green, detailing expected payoffs at each decision stage.
