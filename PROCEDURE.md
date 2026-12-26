# RideGT: Step-by-Step Development Procedure & Roadmap

**Ecosystem Domain:** Urban Mobility & Ride-Sharing Network (Driver Marketplace vs. Robotaxi vs. Commuters & Central Platform)  
**Deliverables:** Multi-module Game-Theoretic Simulation Engine & Interactive Streamlit Dashboard  
**Active Git Branch:** `dev`  
**Package:** `ridegt` (Python $\ge 3.10$)

---

## Overview & Architecture

Every module in this project is powered by a **unified, domain-specific urban mobility demand and network engine** rather than arbitrary numerical matrices.

1. **Shared Market Demand & Payoff Equations (Eqs. 1 & 2):**
   - Logit market share:
     $$s_i = \frac{\exp(\theta_i - \lambda p_i / p_0)}{\sum_{j \in I_z} \exp(\theta_j - \lambda p_j / p_0)}$$
   - Price-elastic total zone market demand:
     $$M_z = d_z \left[1 - \beta \frac{\tilde{p}_z - p_0}{p_0}\right]_+, \quad \text{where } \tilde{p}_z = \sum_{j \in I_z} s_j p_j$$
   - Capacity constraint & unserved competitor spillover:
     $$q_i = \min\left\{K_i, s_i M_z + \rho \sum_{j \in I_z \setminus \{i\}} [s_j M_z - K_j]_+\right\}$$
   - Fleet net profit:
     $$u_i(a_i, a_{-i}) = (p_i - c_i) q_i - f K_i$$

2. **Road Traffic Network & BPR Congestion (Eq. 6):**
   - 12 directed links, 10 paths from Airport ($O$) to Downtown ($D$).
   - Bureau of Public Roads (BPR) link travel latency:
     $$t_e(x_e) = t_e^0 \left[1 + \alpha \left(\frac{x_e}{c_e}\right)^{\beta_c}\right]$$
   - Selfish Wardrop User Equilibrium ($x^{UE}$) vs. Social Optimum ($x^{SO}$) with Braess's paradox demonstration.

---

## Directory Structure

```text
RideGT/
├── .gitignore
├── pyproject.toml
├── README.md
├── PROCEDURE.md                   <-- Step-by-step roadmap and commit guide
├── tests/
│   ├── conftest.py
│   ├── test_domain.py             # Equations (1), (2), and BPR link network
│   ├── test_module1a.py           # IESDS, Support Enumeration, Zero-Sum LP
│   ├── test_module1b.py           # Backward Induction on entry game tree
│   ├── test_module1c.py           # Wardrop UE/SO, Pigou (PoA=4/3), Braess's paradox
│   ├── test_module2a.py           # Minmax (m, μ) and Folk Theorem polygon (V, V*)
│   ├── test_module2b.py           # Grim trigger, periodic cycling, δ* heatmap
│   ├── test_module3.py            # Fictitious play, regret matching, O(1/√T) decay
│   ├── test_module4.py            # Bayesian BNE, VCG DSIC, Pigouvian tolls
│   ├── test_module5.py            # Core LP, Exact & Monte Carlo Shapley
│   └── test_module6.py            # Bidding rings & Q-learning collusion
└── src/
    └── ridegt/
        ├── __init__.py
        ├── domain/                # Core urban ride-sharing economic foundation
        │   ├── __init__.py
        │   ├── models.py          # Data structures (Fleet, Zone, Link, Network)
        │   ├── demand.py          # Logit share, elasticity, spillover, payoffs
        │   └── network.py         # 12-link, 10-path network, BPR latency
        ├── solvers/               # Algorithmic game-theoretic engines
        │   ├── __init__.py
        │   ├── matrix.py          # M1A: IESDS, Support Enumeration, 10x10 Zero-sum LP
        │   ├── tree.py            # M1B: GameTree, InfoSets, Generalized Backward Induction
        │   ├── congestion.py      # M1C: Beckmann Wardrop UE, SO, PoA, Braess
        │   ├── repeated.py        # M2A: Minmax security levels, Convex Hull (V, V*)
        │   ├── triggers.py        # M2B: Automaton, Grim Trigger, Cycles, δ* Heatmap
        │   ├── learning.py        # M3: Fictitious Play, Regret Matching, MWU
        │   ├── bayesian.py        # M4: BNE Monte Carlo, VCG DSIC, Pigouvian Tolls
        │   ├── coalitional.py     # M5: Carpool v(S), Core LP, Exact/MC Shapley
        │   └── adversarial.py     # M6: Collusive Bidding Rings & Q-Learning
        ├── viz/                   # Unified Plotly chart generators
        │   ├── __init__.py
        │   ├── themes.py          # Styling & colorways
        │   ├── envelopes.py       # 2D/3D payoff envelopes
        │   ├── trees.py           # Interactive tree with SPNE paths
        │   ├── maps.py            # Road network traffic flows & bridge
        │   ├── polygons.py        # Feasible & IR polygons
        │   └── heatmaps.py        # 50x50 δ* Heatmaps
        └── dashboard/             # Interactive Streamlit Multi-Page Web App
            ├── app.py             # Main landing page & shared scenario sidebar
            ├── state.py           # Reactive SessionState & caching
            └── pages/             # Pages for Modules 1A through 6
```

---

## Step-by-Step Implementation Sequence

### Step 1: Environment & Project Packaging
- Update `pyproject.toml` with dependencies: `numpy`, `scipy`, `pandas`, `plotly`, `streamlit`, `networkx`, `pytest`.
- Ensure directory scaffolding exists with proper package `__init__.py` files.
- **Suggested Commit Message:**  
  `build: configure project dependencies and package structure in pyproject.toml`

---

### Step 2: Shared Domain Engine (`ridegt.domain`)
- **`models.py`:** Define dataclasses: `ZoneConfig`, `FleetConfig`, `MarketScenario`, `RoadLink`, `RoadNetwork`.
- **`demand.py`:** Implement Equations (1) and (2):
  - Logit split $s_i$, price-elastic market demand $M_z$, competitor spillover $q_i$, fleet net profits $u_i(a_i, a_{-i})$.
  - Matrix generator converting discrete zones and fare strategies into payoffs for Modules 1A, 1B, 2A, 2B, 3.
- **`network.py`:** Implement Equation (6):
  - 12 directed links connecting Airport ($O$) to Downtown ($D$) with BPR latency functions $t_e(x_e)$.
  - Exact 10 non-cyclic paths enumeration.
- **`tests/test_domain.py`:** Unit tests verifying conservation of demand, elasticity bounds, and network path flow aggregation.
- **Suggested Commit Message:**  
  `feat(domain): implement logit demand, capacity spillover payoffs, and BPR road network`

---

### Phase 1 Modules (Core Solvers & UI)

### Step 3: Module 1A — Normal Form, IESDS & Nash Solvers
- **`solvers/matrix.py`:**
  - `solve_iesds()`: LP formulation checking strict dominance by mixed strategies; returns pruned game and logged elimination sequence.
  - `solve_support_enumeration()`: Systematic search over equal support sizes $|S_A| = |S_B|$ solving linear indifference systems (Eq. 3).
  - `solve_zero_sum_lp()`: Dual LP solver for up to $10 \times 10$ zero-sum staging game (Eq. 4).
- **`viz/envelopes.py`:** 2D envelope $g(x) = \min_l \sum_k x_k U[k,l]$ over $\Delta_2$ and 3D surface over $\Delta_3$.
- **`tests/test_module1a.py`:** Verification on Matching Pennies, Rock-Paper-Scissors, Battle of the Sexes.
- **Suggested Commit Message:**  
  `feat(m1a): implement LP-based IESDS, support enumeration, and zero-sum solver`

---

### Step 4: Module 1B — Extensive Form & Generalized Backward Induction
- **`solvers/tree.py`:**
  - Game tree representations with decision nodes, terminal nodes, and information sets.
  - 3-stage surge pricing tree: Platform commits to surge $s \in S$, Rival enters/exits $e \in \{\text{In}, \text{Out}\}$, simultaneous driver bonus vs. undercutting subgame with imperfect information set $I_R^s$.
  - Generalized backward induction algorithm: folds embedded subgames using Module 1A solver, yielding Subgame Perfect Equilibrium (SPNE) profiles.
- **`viz/trees.py`:** Interactive Plotly tree diagram highlighting information sets and active SPNE paths.
- **`tests/test_module1b.py`:** Verification against textbook entry game and subgame perfect folding.
- **Suggested Commit Message:**  
  `feat(m1b): implement extensive form game tree and generalized backward induction solver`

---

### Step 5: Module 1C — Congestion Game & Price of Anarchy (PoA)
- **`solvers/congestion.py`:**
  - Frank-Wolfe / SciPy convex solver for Beckmann potential:
    $$\min_x \sum_e \int_0^{x_e} t_e(\omega) d\omega \quad \Longrightarrow \quad x^{UE}$$
  - Social optimum solver: $\min_x \sum_e x_e t_e(x_e) \Longrightarrow x^{SO}$.
  - Price of Anarchy calculation: $\text{PoA}(d) = \frac{TC(x^{UE})}{TC(x^{SO})}$.
  - Braess's Paradox evaluation: compare $TC(x^{UE}; c_b)$ vs. $TC(x^{UE}; 0)$ across bridge capacity $c_b$.
- **`viz/maps.py`:** Network graph visualizing equilibrium path flows, link travel times, and bridge capacity.
- **`tests/test_module1c.py`:** Verification on Pigou's network ($\text{PoA} = 4/3$) and classical Braess paradox network.
- **Suggested Commit Message:**  
  `feat(m1c): implement Wardrop user equilibrium, social optimum, and Braess paradox analyzer`

---

### Step 6: Module 2A — Repeated Game Geometry & Security Bounds
- **`solvers/repeated.py`:**
  - Pure minmax security level: $m_i = \min_{a_j} \max_{a_i} u_i(a_i, a_j)$.
  - Mixed minmax security level via LP: $\mu_i = \min_{\alpha_j, v} v \text{ s.t. } \sum_l \alpha_{j,l} U_i[k,l] \le v \;\forall k$.
  - 2D Feasible payoff polygon $V = \text{conv}\{u(a)\}$ and Individually Rational polygon $V^* = \{v \in V : v_i \ge \mu_i\}$.
- **`viz/polygons.py`:** Plotly rendering of $V$, $V^*$, stage Nash equilibria, and security floors $m_i, \mu_i$.
- **`tests/test_module2a.py`:** Unit tests verifying $\mu_i \le m_i$ and boundary consistency.
- **Suggested Commit Message:**  
  `feat(m2a): implement pure and mixed minmax security calculators and Folk Theorem polygon plotter`

---

### Step 7: Module 2B — Trigger Strategies & $\delta^*$ Heatmap
- **`solvers/triggers.py`:**
  - $K$-step cycle generator for interior target payoffs $v \in V^*$ using Carathéodory theorem and largest-remainder rounding.
  - Grim Trigger automaton with Nash reversion ($e_i = u_i(\alpha^{NE})$) and minimax punishment ($e_i = \mu_i$).
  - Augmented stage game payoff matrix $\tilde{U}_i^k(a; \delta)$ (Eq. 10).
  - Minimum patience discount factor computation: $\delta^*(v) = \max_i \frac{d_i - v_i}{d_i - e_i}$.
  - $50 \times 50$ grid discretization over $V^*$.
- **`viz/heatmaps.py`:** Interactive $\delta^*$ heatmap with non-supportable hatched regions and discounted payoff trajectory plots.
- **`tests/test_module2b.py`:** Verification against closed-form Prisoner's Dilemma patience threshold $\delta^* = \frac{d-v}{d-e}$.
- **Suggested Commit Message:**  
  `feat(m2b): implement grim trigger automaton, periodic cycling, and 50x50 delta heatmap`

---

### Step 8: Midterm Checkpoint Streamlit Dashboard (Phase 1 UI)
- **`dashboard/app.py` & `dashboard/state.py`:** Multi-page layout, responsive sidebar for city scenario parameters ($d_z, K_i, c_i, \lambda, \beta, \delta$), caching.
- Pages for **1A** (Fare & Zone Game), **1B** (Surge Tree), **1C** (Road Network & PoA), **2A** (Folk Theorem), **2B** (Trigger Strategies).
- **Suggested Commit Message:**  
  `feat(dashboard): integrate Phase 1 modules (1A-2B) into multi-page Streamlit dashboard`

---

### Phase 2 Modules (Rolling Implementation: Weeks 5–8)

### Step 9: Module 3 — Multi-Agent Learning Dynamics
- **`solvers/learning.py`:**
  - Fictitious Play, Regret Matching, and Multiplicative Weights algorithms ($N = 2 \dots 10$ fleets, $T = 5{,}000 \dots 20{,}000$ rounds).
  - Track empirical strategy convergence and average external regret decay ($O(1/\sqrt{T})$).
  - Demonstrate convergence under ample capacity vs. Edgeworth cycle oscillations under capacity constraints.
- **Suggested Commit Message:**  
  `feat(m3): implement multi-agent learning dynamics with Fictitious Play and Regret Matching`

---

### Step 10: Module 4 — Bayesian Games, VCG & Central Control
- **`solvers/bayesian.py`:**
  - Continuous private valuation types $\theta_i \sim F_i$ with $1{,}000+$ Monte Carlo draws.
  - Pay-as-bid Bayesian Nash Equilibrium (BNE) vs. VCG auction mechanism.
  - DSIC visual proof: plot agent utility over misreported types $\hat{\theta}_i \in [\theta_{\min}, \theta_{\max}]$.
  - Pigouvian marginal-cost link tolls $\tau_e = x_e^{SO} t'_e(x_e^{SO})$ on Module 1C network proving $\text{PoA} \to 1.0$.
- **Suggested Commit Message:**  
  `feat(m4): implement Bayesian auction simulator, VCG mechanism with DSIC proofs, and Pigouvian tolls`

---

### Step 11: Module 5 — Coalitional Game Theory & The Shapley Value
- **`solvers/coalitional.py`:**
  - Shared corridor carpooling characteristic function $v(S)$.
  - Linear Program (`scipy.optimize.linprog`) with $2^N - 1$ constraints to test Core non-emptiness ($N = 8 \dots 12$).
  - Exact Shapley Value calculation ($O(2^N)$) and Monte Carlo Permutation Estimator ($N = 25 \dots 50$, $2{,}000+$ permutations).
  - Runtime comparison and approximation error analysis.
- **Suggested Commit Message:**  
  `feat(m5): implement carpool coalitional game, Core LP solver, and exact/Monte-Carlo Shapley value`

---

### Step 12: Module 6 — Adversarial Stress Testing & RL Collusion
- **`solvers/adversarial.py`:**
  - Bidding ring collusion attacks against Module 4 auction with optimal reserve price defense.
  - Multi-Agent Q-learning algorithmic tacit collusion simulator and comparison against Module 2A/2B theoretical patience bounds.
- **Suggested Commit Message:**  
  `feat(m6): implement bidding ring adversarial stress test and Q-learning tacit collusion simulator`

---

### Step 13: Final Integration, Dashboard Completion & Test Suite
- Integrate Modules 3–6 pages into the Streamlit dashboard.
- Finalize `tests/` across all modules with complete test coverage.
- Final documentation and code formatting.
- **Suggested Commit Message:**  
  `feat(dashboard): finalize unified 6-module dashboard and full verification test suite`
