# Module 2A: Repeated Interactions & Folk Theorem Geometry

## 1. Theoretical Grounding
In urban ride-hailing, platforms do not compete once; they interact continuously across thousands of daily dispatch intervals. Module 2A formalizes infinitely repeated games:
$$G^\infty(\delta) = \sum_{t=0}^\infty \delta^t u_i(a^t)$$
where $\delta \in (0, 1)$ is the common discount factor representing frequency of interaction and platform patience.

### Security Levels (Minmax Payoffs)
A platform's minmax value is the lowest payoff the rival can force it to receive:
1. **Pure Minmax Security Level ($m_i$):**
   $$m_i = \min_{a_{-i} \in A_{-i}} \max_{a_i \in A_i} u_i(a_i, a_{-i})$$
2. **Mixed Minmax Security Level ($\mu_i$):**
   $$\mu_i = \min_{\sigma_{-i} \in \Delta(A_{-i})} \max_{a_i \in A_i} u_i(a_i, \sigma_{-i})$$
   Because randomized rival punishments can be more punishing than pure actions, $m_i \ge \mu_i$. The mixed minmax value $\mu_i$ is computed via dual linear programming.

### Payoff Geometry: Feasible ($V$) and Individually Rational ($V^*$)
- **Feasible Payoff Set ($V$):** The convex hull of all pure action payoff pairs:
  $$V = \text{Conv}\left(\{ (u_A(a), u_B(a)) \mid a \in A_A \times A_B \}\right)$$
- **Individually Rational Set ($V^*$):** Payoffs strictly improving upon security floors:
  $$V^* = \{ (v_A, v_B) \in V \mid v_A > \mu_A \text{ and } v_B > \mu_B \}$$
- **Friedman / Fudenberg-Maskin Folk Theorem:** Any payoff profile $v \in V^*$ can be sustained as a Subgame Perfect Nash Equilibrium (SPNE) of $G^\infty(\delta)$ for sufficiently patient players ($\delta \to 1$).

---

## 2. Concrete Numerical Example

Suppose a duopoly stage game generates four pure outcome payoff pairs:
- Both Low Fare: $(\$3,200, \$3,200)$ (Stage Nash)
- Both High Fare: $(\$3,900, \$3,900)$ (Cooperative Collusion)
- A High, B Low: $(\$1,800, \$4,600)$
- A Low, B High: $(\$4,600, \$1,800)$

1. **Security Level Calculation:**
   Fleet B can punish Fleet A by always playing Low Fare. Fleet A's best response to Low is Low, yielding \$3,200. Thus, mixed minmax security level $\mu_A = \$3,200$ and $\mu_B = \$3,200$.
2. **Feasible Set $V$:** The quadrilateral formed by connecting the four extremal points in $\mathbb{R}^2$.
3. **Individually Rational Set $V^*$:** The sub-region of $V$ where $v_A > \$3,200$ and $v_B > \$3,200$. The cooperative payoff $(\$3,900, \$3,900)$ lies strictly inside $V^*$, proving tacit collusion can be sustained.

---

## 3. How to Use in the App

1. Select **Module 2A: Folk Theorem** from the sidebar.
2. **Choose Game Preset:** Toggle between the *3x3 Fare War* and *4x4 Multi-Zone Competition*.
3. **Read Minmax Floor Metrics:** Observe pure ($m_A, m_B$) and mixed ($\mu_A, \mu_B$) security bounds in the top metric display.
4. **Interactive Folk Theorem Plot:**
   - Gray dashed polygon outlines the **Feasible Set ($V$)**.
   - Bright green shaded region shows the **Folk Theorem Region ($V^*$)**.
   - Dotted red/blue crosshairs mark the minmax security levels $\mu_A$ and $\mu_B$.
   - Red stars display the one-shot Stage Nash Equilibria.
