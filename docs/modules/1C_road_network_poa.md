# Module 1C: Traffic Congestion, Wardrop Equilibrium & Price of Anarchy

## 1. Theoretical Grounding
Module 1C links ride-hailing vehicle routing to classical traffic assignment, quantifying the efficiency loss caused by selfish route choice versus socially coordinated vehicle routing.

### 1. Link Performance Function (BPR Curve)
Congestion on each road link $e$ is characterized by the standard Bureau of Public Roads (BPR) latency formula:
$$t_e(x_e) = t_e^0 \left[1 + \alpha \left(\frac{x_e}{c_e}\right)^\beta\right]$$
where:
- $t_e^0$: free-flow traversal time (minutes).
- $c_e$: practical road carrying capacity.
- $\alpha = 0.15, \beta = 4.0$: standard empirical BPR curvature exponents.

### 2. Wardrop First Principle (User Equilibrium - UE)
At user equilibrium, no commuter or ride-hailing driver can unilaterally decrease their travel time by switching paths:
$$x_p > 0 \implies C_p(\mathbf{x}) = \min_{p'} C_{p'}(\mathbf{x}) = \mu_{OD}$$
This non-atomic congestion game is solved via the **Beckmann Mathematical Program**:
$$\min_{\mathbf{x}} \sum_{e \in E} \int_0^{x_e} t_e(w) \, dw \quad \text{s.t. conservation of flow}$$

### 3. System Optimum (SO)
The system optimum minimizes total travel time experienced across all drivers:
$$\min_{\mathbf{x}} T(\mathbf{x}) = \sum_{e \in E} x_e \cdot t_e(x_e) \quad \text{s.t. conservation of flow}$$
Solved using the convex **Frank-Wolfe algorithm** with all-or-nothing shortest path directions and line-search step size optimization.

### 4. Price of Anarchy (PoA) & Braess's Paradox
- **Price of Anarchy:**
  $$\text{PoA} = \frac{\text{Total Travel Time at Wardrop UE}}{\text{Total Travel Time at System Optimum}} = \frac{\sum_e x_e^{UE} t_e(x_e^{UE})}{\sum_e x_e^{SO} t_e(x_e^{SO})} \ge 1.0$$
  By Roughgarden's theorem, for polynomial latency functions of degree $\beta=4$, $\text{PoA} \le 2.15$.
- **Braess's Paradox:** Adding a high-capacity bridge link to a road network can increase user equilibrium travel times for all commuters.

---

## 2. Concrete Numerical Example (Pigou Network)

Consider two parallel routes connecting an Origin to a Destination with total vehicle demand $d = 1000$:
- **Route 1 (Congested Bridge):** $t_1(x_1) = 10 \cdot (1 + (x_1 / 500)^4)$
- **Route 2 (Long Bypass):** $t_2(x_2) = 50$ (fixed travel time)

1. **User Equilibrium (Selfish Drivers):**
   Drivers enter Route 1 until its travel time matches Route 2:
   $$10 \cdot (1 + (x_1 / 500)^4) = 50 \implies (x_1 / 500)^4 = 4 \implies x_1 \approx 707$$
   Remaining $x_2 = 1000 - 707 = 293$ drivers take Route 2.
   Both routes take 50 minutes. Total travel time $= 1000 \times 50 = 50,000 \text{ veh-min}$.
2. **System Optimum:**
   Marginal travel cost optimization routes fewer vehicles on the bridge ($x_1 \approx 530$) and more on the bypass ($x_2 \approx 470$), reducing total system latency to $\approx 41,200 \text{ veh-min}$.
3. **Empirical PoA:**
   $$\text{PoA} = \frac{50,000}{41,200} \approx 1.213$$

---

## 3. How to Use in the App

1. Go to **Module 1C: Road Network PoA** from the sidebar.
2. **Inspect Route Flow Distributions:** View comparative metric cards showing Wardrop UE Latency vs. Social Optimum Latency and the resulting PoA.
3. **Price of Anarchy vs. Load Curve:** The interactive Plotly graph plots empirical PoA across vehicle demand levels from 500 to 4,000 commuters alongside Roughgarden's theoretical bound of 2.15.
4. **Braess's Paradox Tab:** Switch to the *Braess's Paradox Analysis* tab to sweep bridge capacity and observe the paradox in action.
