# Module 6: Adversarial Stress Testing & Counterfactuals

## 1. Theoretical Grounding
Module 6 subjects the market mechanisms and learning algorithms to adversarial stress testing, examining collusion vulnerabilities and defense strategies.

### 1. Bidding Ring Collusion in Municipal Dispatch Auctions
A subset of strategic fleet operators forms a buyer cartel (bidding ring):
- **Adversarial Shading:** Ring members designate an internal lowest-cost winner $i^*$. All other conspirators inflate their bids or withdraw from the auction, allowing the winner to shade their bid up to the ring's target margin:
  $$b_j^{\text{ring}} = (1 + \mu_{\text{shading}}) \cdot b_j^{\text{truthful}}, \quad \forall j \in \text{Ring} \setminus \{i^*\}$$
- **Impact:** In a second-price or VCG auction, this suppresses competition and forces the municipal transit agency to pay inflated rates, reducing procurement surplus.
- **Reserve Price Defense:** The agency sets an optimal reserve price $r^*$. Any bid exceeding $r^*$ is rejected, forcing cartel members to bid competitively or forfeit contracts.

### 2. Multi-Agent Q-Learning and Autonomous Algorithmic Collusion
Autonomous pricing algorithms powered by deep reinforcement learning or tabular Q-learning can learn tacit collusion without explicit communication.
- Each agent updates its action-value matrix using the standard Bellman equation:
  $$Q_i(s, a_i) \leftarrow (1 - \alpha) Q_i(s, a_i) + \alpha \left[ u_i(a_i, a_{-i}) + \gamma \max_{a_i'} Q_i(s', a_i') \right]$$
- **Supra-Competitive Pricing:** Over repeated episodes with high exploration decay and discount factors ($\gamma \approx 0.95$), independent Q-learning algorithms discover that mutual high pricing delivers higher discounted returns than mutual price-cutting, stabilizing at prices strictly above static competitive Nash levels.

---

## 2. Concrete Numerical Example

### Auction Shading vs. Reserve Defense
- True Dispatch Costs: Fleet 1 = \$14, Fleet 2 = \$16, Fleet 3 = \$22.
- **Competitive VCG Auction:**
  - Winner: Fleet 1. Payment: Second-lowest bid $= \$16$. Procurement Cost $= \$16$.
- **Collusive Bidding Ring (Fleets 1 & 2):**
  - Fleet 2 inflates bid to \$25.
  - Winner: Fleet 1. New second-lowest bid $= \min(25, 22) = \$22$.
  - Procurement Cost rises from \$16 to \$22 (+37.5% cost increase).
- **Agency Defense via Reserve Price ($r = \$18$):**
  - The payment is capped at $\min(\$22, \$18) = \$18$, restoring \$4 in municipal surplus.

---

## 3. How to Use in the App

1. Go to **Module 6: Adversarial Stress** from the sidebar.
2. **Bidding Ring Collusion Tab:**
   - Adjust the ring bid shading percentage slider $\mu_{\text{shading}} \in [0\%, 100\%]$.
   - Toggle the *Algorithmic Reserve Price Defense* checkbox.
   - Inspect the bar chart comparing auction revenue under competitive, collusive, and defended market conditions.
3. **Autonomous Q-Agents Collusion Tab:**
   - Set learning parameters: learning rate $\alpha$, discount factor $\gamma$, and episode count.
   - Click **Run Q-Learning Pricing Simulation**.
   - Watch the price trajectory chart demonstrate whether autonomous agents converge to competitive Nash pricing or learn tacit collusion above competitive floors.
