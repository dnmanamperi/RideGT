# Module 3: Multi-Agent Reinforcement Learning & Regret Minimization

## 1. Theoretical Grounding
Module 3 models how decentralized algorithms learn to price dynamically without centralized coordination or full information about rival payoffs.

### 1. Hart-Mas-Colell Regret Matching
At each round $t$, an agent tracks the cumulative counterfactual regret of having played action $a$ instead of another available action $a'$:
$$R_i^T(a, a') = \max\left(0, \frac{1}{T} \sum_{t=1}^T \left[ u_i(a', s_{-i}^t) - u_i(s_i^t, s_{-i}^t) \right]\right)$$
If agent $i$ played action $a$ in round $t$, its probability of switching to action $a' \ne a$ in round $t+1$ is proportional to its positive regret:
$$P_i^{t+1}(a' \mid a) = \frac{R_i^t(a, a')}{\mu}, \quad \text{where } \mu \ge \max_{a, a'} R_i^t(a, a')$$
**Theoretical Guarantee:** When all players employ Regret Matching, the empirical distribution of joint play converges to the set of **Coarse Correlated Equilibria (CCE)**, and average external regret asymptotically vanishes ($R_i^T / T \to 0$).

### 2. Discrete Fictitious Play
Each platform maintains an empirical frequency histogram of its opponent's historical action choices:
$$\bar{\sigma}_{-i}^t(a_{-i}) = \frac{1}{t} \sum_{\tau=1}^t \mathbf{1}\{s_{-i}^\tau = a_{-i}\}$$
At step $t+1$, the platform chooses the pure greedy best-response against this empirical belief:
$$s_i^{t+1} = \arg\max_{a_i \in A_i} u_i(a_i, \bar{\sigma}_{-i}^t)$$

---

## 2. Concrete Numerical Example

In a $2 \times 2$ pricing game (Low vs. High):
- **Round 1:** Fleet A plays High (\$26), Fleet B plays Low (\$20).
  - Realized payoff for A: \$1,800.
  - Counterfactual payoff if A had chosen Low: \$3,200.
  - Regret for not playing Low: $R_A(\text{High} \to \text{Low}) = 3200 - 1800 = \$1,400$.
- **Round 2 Probabilities:**
  - Fleet A shifts probability mass toward Low in direct proportion to \$1,400.
- Over 500 iterations, both fleets' average regrets decay toward zero as action probabilities converge to equilibrium.

---

## 3. How to Use in the App

1. Navigate to **Module 3: Multi Agent Learning** from the sidebar.
2. **Configure Learning Parameters:**
   - Select algorithm: **Regret Matching** or **Fictitious Play**.
   - Set learning horizon (e.g., $T = 500$ steps).
3. **Regret Convergence Graph:** Track empirical average regret over rounds, verifying that it decays toward 0.
4. **Strategy Evolution Plot:** Observe the time-series trajectory of action probabilities (e.g., proportion of time spent choosing High Fare vs. Low Fare).
