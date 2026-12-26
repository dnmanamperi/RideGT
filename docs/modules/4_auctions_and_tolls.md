# Module 4: Mechanism Design: Bayesian VCG Auctions & Pigouvian Tolls

## 1. Theoretical Grounding
Module 4 explores market design and regulatory mechanisms to align private platform incentives with social welfare.

### 1. Bayesian Incentive-Compatible VCG Dispatch Auction
When a municipal transit agency dispatches high-priority airport commuter trips to private fleet operators with private marginal costs $c_i \sim F_i$, standard posted pricing causes strategic markup. The **Vickrey-Clarke-Groves (VCG)** mechanism ensures truthful bidding in dominant strategies (DSIC).

- **Allocation Rule:** The auctioneer assigns the dispatch contract to the operator submitting the lowest claimed cost:
  $$i^* = \arg\min_{i \in \mathcal{N}} b_i$$
- **Clarke Pivot Payment Rule:** The winning operator $i^*$ is paid the second-lowest bid:
  $$p_{i^*} = \min_{j \ne i^*} b_j$$
- **Truthfulness (DSIC):** Bidding one's true cost $b_i = c_i$ is a weakly dominant strategy for every bidder, regardless of what rival fleets bid.

### 2. Pigouvian Congestion Pricing on Road Networks
Unregulated commuters and ride-hailing drivers create congestion externalities on road links. The **first-best Pigouvian toll** forces each driver to internalize the marginal travel delay they impose on all other users:
$$\tau_e^* = x_e^* \cdot t_e'(x_e^*) = x_e^* \cdot \left[ t_e^0 \cdot \frac{\alpha \beta}{c_e} \left(\frac{x_e^*}{c_e}\right)^{\beta - 1} \right]$$
When toll $\tau_e^*$ is charged on every link, the decentralized Wardrop User Equilibrium flow exactly matches the System Optimum flow ($\mathbf{x}^{UE} = \mathbf{x}^{SO}$), reducing the Price of Anarchy to 1.0.

---

## 2. Concrete Numerical Example

### VCG Truthful Bidding Verification
- Bidder 1's true operating cost is $c_1 = \$15.00$.
- The lowest rival bid is $b_2 = \$20.00$.
- **Truthful Bid ($b_1 = \$15.00$):** Bidder 1 wins and receives $p_1 = \$20.00$. Net Utility $= 20.00 - 15.00 = \$5.00$.
- **Underbidding ($b_1 = \$10.00$):** Wins, receives \$20.00. Net Utility $= 20.00 - 15.00 = \$5.00$ (no gain).
- **Overbidding ($b_1 = \$22.00$):** Loses to Bidder 2. Net Utility $= \$0.00$.
- Result: Expected utility forms an inverted-V peak at $b_1 = c_1 = \$15.00$.

### Pigouvian Toll on a Saturated Link
- Link Parameters: $t_e^0 = 10 \text{ min}$, capacity $c_e = 500$, flow $x_e^* = 600$, $\alpha = 0.15, \beta = 4$.
- Latency derivative:
  $$t_e'(x_e) = 10 \times \frac{0.15 \times 4}{500} \times \left(\frac{600}{500}\right)^3 = 0.012 \times 1.728 = 0.0207 \text{ min/veh}$$
- Pigouvian Toll:
  $$\tau_e^* = 600 \times 0.0207 \approx 12.44 \text{ min-equivalent toll}$$

---

## 3. How to Use in the App

1. Open **Module 4: Auctions and Tolls** from the sidebar.
2. **VCG Truthfulness Curve:** Examine the interactive plot sweeping reported bid $b_1 \in [\$5, \$35]$ against true cost $c_1 = \$15.00$. Observe that bidder surplus is maximized at the dashed vertical line representing truthful cost disclosure.
3. **Pigouvian Link Toll Table:** View the calculated optimal congestion tolls across all road network links and observe how Pigouvian pricing eliminates the efficiency gap of selfish routing.
