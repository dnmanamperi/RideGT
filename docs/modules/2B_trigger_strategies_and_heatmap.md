# Module 2B: Dynamic Collusion, Trigger Strategies & Patience Heatmaps

## 1. Theoretical Grounding
Module 2B operationalizes the Folk Theorem by modeling explicit dynamic enforcement mechanisms: how algorithmic pricing agents detect cheating and execute punishment.

### 1. Grim Trigger Strategy Automaton
A 2-state finite automaton modeling permanent retaliation:
- **State 1 (Cooperation $C$):** Play the collusive action profile $a^{\text{col}}$. Transition to State 2 if any deviation is observed.
- **State 2 (Punishment $P$):** Play the mutual minmax punishment profile $a^{\text{pun}}$ forever.

### 2. Critical Discount Factor ($\delta^*$)
Under the One-Shot Deviation Principle, cooperation is incentive-compatible if and only if the discounted present value of continuing collusion exceeds the one-time gain from cheating followed by eternal punishment:
$$\sum_{t=0}^\infty \delta^t u_i^{\text{col}} \ge u_i^{\text{dev}} + \sum_{t=1}^\infty \delta^t u_i^{\text{pun}}$$
Solving for $\delta$ yields the critical patience threshold:
$$\frac{u_i^{\text{col}}}{1 - \delta} \ge u_i^{\text{dev}} + \frac{\delta \cdot u_i^{\text{pun}}}{1 - \delta} \implies \delta^* = \frac{u_i^{\text{dev}} - u_i^{\text{col}}}{u_i^{\text{dev}} - u_i^{\text{pun}}}$$
- If the market discount factor $\delta \ge \max(\delta_A^*, \delta_B^*)$, tacit collusion is sustained as an SPNE.
- If $\delta < \delta^*$, platforms inevitably succumb to short-term price undercutting.

### 3. $K$-Step Alternating Market-Sharing Cycles
When a single pure action cannot achieve an asymmetric target payoff $v^* \in V^*$, platforms alternate across a periodic sequence of pure action profiles $\langle a^0, a^1, \dots, a^{K-1} \rangle$ over time using largest-remainder integer rounding.

---

## 2. Concrete Numerical Example

Using the duopoly payoffs:
- Collusive Profit: $u^{\text{col}} = \$3,900$
- Cheating Deviation: $u^{\text{dev}} = \$4,600$
- Minmax Punishment: $u^{\text{pun}} = \$3,200$

Calculating the threshold discount factor:
$$\delta^* = \frac{4600 - 3900}{4600 - 3200} = \frac{700}{1400} = 0.50$$
- If daily interest rates and pricing intervals correspond to $\delta = 0.85 > 0.50$, the Grim Trigger strategy supports tacit collusion.
- If $\delta = 0.40 < 0.50$, the future punishment is too heavily discounted, making deviation profitable.

---

## 3. How to Use in the App

1. Open **Module 2B: Trigger Strategies** from the sidebar.
2. **50x50 Patience Heatmap ($\delta^*$):** Examine the 2D contour map sweeping across the entire individually rational space $V^*$. Lighter/cooler zones indicate regions requiring high patience ($\delta^* \to 1$), while darker zones represent easily sustainable collusive profiles.
3. **Interactive Automaton Simulation:**
   - Adjust the platform discount factor slider $\delta \in [0.1, 0.99]$.
   - Inject a simulated deviation at step $T = 5$ to observe the automaton trip from Cooperation to eternal Grim Trigger punishment.
   - Inspect the discounted payoff trajectory graph comparing actual payoffs against the mutual minmax benchmark.
