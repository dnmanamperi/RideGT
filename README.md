# RideGT: A Game-Theoretic Simulation Dashboard for an Urban Ride-Sharing Ecosystem

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 33 Passed](https://img.shields.io/badge/tests-33%20passed-brightgreen.svg)](tests/)
[![Dashboard: Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)

**RideGT** is an interactive, multi-agent computational platform and simulation dashboard modeling strategic competition, network congestion, repeated collusion, and regulatory mechanisms in urban ride-sharing ecosystems (e.g., human-driven platforms like Uber/Lyft alongside autonomous robotaxi fleets like Waymo).

---

## 📌 Table of Contents

- [Overview & Motivation](#-overview--motivation)
- [System Architecture](#-system-architecture)
- [Modules & Theoretical Grounding](#-modules--theoretical-grounding)
  - [Module 1A: Strategic Pricing & Zone Allocation](#module-1a-strategic-pricing--zone-allocation)
  - [Module 1B: Sequential Dynamic Pricing & Asymmetric Information](#module-1b-sequential-dynamic-pricing--asymmetric-information)
  - [Module 1C: Traffic Congestion, Wardrop Equilibrium & Price of Anarchy](#module-1c-traffic-congestion-wardrop-equilibrium--price-of-anarchy)
  - [Module 2A: Repeated Interactions & Folk Theorem Geometry](#module-2a-repeated-interactions--folk-theorem-geometry)
  - [Module 2B: Dynamic Collusion, Trigger Strategies & Patience Heatmaps](#module-2b-dynamic-collusion-trigger-strategies--patience-heatmaps)
  - [Module 3: Multi-Agent Reinforcement Learning & Regret Minimization](#module-3-multi-agent-reinforcement-learning--regret-minimization)
  - [Module 4: Mechanism Design: Bayesian VCG Auctions & Pigouvian Tolls](#module-4-mechanism-design-bayesian-vcg-auctions--pigouvian-tolls)
  - [Module 5: Cooperative Game Theory: Carpooling Coalitions & Shapley Values](#module-5-cooperative-game-theory-carpooling-coalitions--shapley-values)
  - [Module 6: Adversarial Stress Testing & Counterfactuals](#module-6-adversarial-stress-testing--counterfactuals)
- [Installation & Setup](#-installation--setup)
- [Running the Dashboard](#-running-the-dashboard)
- [Running Test Suite](#-running-test-suite)
- [Project Directory Layout](#-project-directory-layout)
- [License](#-license)

---

## 🏙 Overview & Motivation

Urban ride-hailing platforms operate at the intersection of non-cooperative game theory, network congestion economics, and market design. When multiple profit-maximizing operators interact on shared urban road networks:
1. **Oligopoly Competition:** Platforms compete on zone coverage and surge multipliers subject to asymmetric vehicle operating and fixed capacity costs.
2. **Network Routing Externalities:** Individual commuter routing choices lead to Wardrop user equilibrium rather than social optimum travel latency (quantified by the Price of Anarchy and Braess's paradox).
3. **Repeated Interaction Dynamics:** Frequent pricing cycles create opportunities for tacit algorithmic collusion above minmax security floors.
4. **Market & Regulatory Interventions:** City transit authorities require truthful incentive-compatible mechanisms (VCG auctions, first-best marginal-cost Pigouvian tolls) and equitable cost-sharing schemes (Shapley value allocations).

RideGT brings these dimensions together into an end-to-end analytical framework and interactive simulation dashboard.

---

## 🏗 System Architecture

RideGT is designed cleanly with layered domain models, pure mathematical solvers, and an interactive Streamlit presentation layer:

```
┌────────────────────────────────────────────────────────┐
│             Streamlit Multi-Page Dashboard             │
│   (Dashboard.py + 9 Domain Pages + State Controller)   │
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│                  Game-Theoretic Solvers                │
│  - Matrix Games (IESDS, Support Enum, LP)              │
│  - Extensive Game Trees & Backward Induction           │
│  - Convex Latency Frank-Wolfe Optimization             │
│  - Folk Theorem Half-Plane Clipping & Convex Hulls     │
│  - Grim Trigger Automata & Discount Bound Sweepers     │
│  - Regret Matching & Multi-Agent Q-Learning            │
│  - Bayesian VCG Auction & Pigouvian Link Tolls         │
│  - Cooperative Core Linear Program & Shapley Value     │
│  - Bidding Ring Shading & Tacit Collusion Simulation   │
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│                   Domain Engine Models                 │
│  - Fleet Specifications & Asymmetric Cost Structures   │
│  - Multi-Zone Spatial Commuter Demand & Cross-Surge    │
│  - BPR Road Network Topology (Nodes, Directed Links)   │
└────────────────────────────────────────────────────────┘
```

---

## 🔬 Modules & Theoretical Grounding

### Module 1A: Strategic Pricing & Zone Allocation
- **Theoretical Basis:** Static Simultaneous Games with Complete Information ($G = \langle \mathcal{N}, (A_i), (u_i) \rangle$).
- **Features:** 
  - Generates realistic bimatrix games from spatial demand curves and fleet cost parameters.
  - Solves iterated elimination of strictly dominated strategies (IESDS) via linear programming over mixed-strategy simplices.
  - Exact Support Enumeration finding all pure and mixed-strategy Nash equilibria (PSNE & MSNE).
  - Minimax Zero-Sum LP formulation and 2D continuous payoff envelopes.

### Module 1B: Sequential Dynamic Pricing & Asymmetric Information
- **Theoretical Basis:** Dynamic Games of Complete & Imperfect Information in Extensive Form.
- **Features:**
  - 3-stage game tree: Platform Leader sets baseline surge pricing $\rightarrow$ Nature reveals real-time rain/demand shock with prior $P(\theta)$ $\rightarrow$ Platform Follower responds under imperfect information sets.
  - Solves Subgame Perfect Nash Equilibria (SPNE) via generalized backward induction across subgames.

### Module 1C: Traffic Congestion, Wardrop Equilibrium & Price of Anarchy
- **Theoretical Basis:** Non-Atomic Congestion Games, Wardrop User Equilibrium (UE), and System Social Optimum (SO).
- **Features:**
  - Realistic multi-route urban road network with Bureau of Public Roads (BPR) link performance functions:
    $$t_e(x_e) = t_e^0 \left[1 + \alpha \left(\frac{x_e}{c_e}\right)^\beta\right]$$
  - Computes Wardrop UE (Beckmann convex optimization) and System Optimum SO via Frank-Wolfe convex optimization.
  - Empirical Price of Anarchy (PoA) computation: $\text{PoA} = \frac{T(\mathbf{x}^{UE})}{T(\mathbf{x}^{SO})}$ against Roughgarden's theoretical polynomial bound $(\le 2.15 \text{ for } \beta=4)$.
  - Interactive demonstration of **Braess's Paradox**, demonstrating cases where expanding network capacity strictly degrades total system travel time.

### Module 2A: Repeated Interactions & Folk Theorem Geometry
- **Theoretical Basis:** Infinitely Repeated Games ($G^\infty(\delta)$) and the Friedman / Fudenberg-Maskin Folk Theorems.
- **Features:**
  - Computes pure ($m_i$) and mixed ($\mu_i$) minmax security floors via zero-sum linear programming.
  - Convex hull construction of feasible payoff region ($V$) and Sutherland-Hodgman half-plane clipping to determine the individually rational folk theorem space ($V^*$).

### Module 2B: Dynamic Collusion, Trigger Strategies & Patience Heatmaps
- **Theoretical Basis:** Subgame Perfect Collusion, Grim Trigger Automata, and $K$-step Alternating Cycles.
- **Features:**
  - Computes critical discount factor $\delta^*$ guaranteeing sustained tacit collusion:
    $$\delta^* = \frac{u_i^{\text{dev}} - u_i^{\text{col}}}{u_i^{\text{dev}} - u_i^{\text{pun}}}$$
  - Full $50 \times 50$ parameter sweep generating a 2D patience threshold heatmap over the entire individually rational space.
  - State machine simulating Grim Trigger dynamic paths, cooperative cycles, and deviation penalties over finite horizons.

### Module 3: Multi-Agent Reinforcement Learning & Regret Minimization
- **Theoretical Basis:** Online Learning, Blackwell's Approachability, Hart-Mas-Colell Regret Matching, and Fictitious Play.
- **Features:**
  - Polynomial-time Regret Matching converging empirically to the set of Coarse Correlated Equilibria (CCE).
  - Empirical time-average strategy distribution trajectories and cumulative external regret convergence ($R_i^T / T \to 0$).

### Module 4: Mechanism Design: Bayesian VCG Auctions & Pigouvian Tolls
- **Theoretical Basis:** Bayesian Games, Groves-Clarke Vickrey Mechanism, and First-Best Marginal Cost Pricing.
- **Features:**
  - Truthful Dominant-Strategy Incentive Compatible (DSIC) dispatch auctions computing Clarke pivot payments.
  - Verification curve confirming that bidder utility strictly peaks at truthful private cost reporting.
  - First-best Pigouvian congestion tolls internalizing link marginal negative externalities:
    $$\tau_e^* = x_e^* \cdot t_e'(x_e^*)$$

### Module 5: Cooperative Game Theory: Carpooling Coalitions & Shapley Values
- **Theoretical Basis:** Transferable Utility (TU) Games $(N, v)$ and Axiomatic Fair Division.
- **Features:**
  - Superadditive characteristic functions modeling shared vehicle trip detour latencies.
  - Exact Shapley value calculation and Monte Carlo permutations for larger fleets.
  - Core non-emptiness verification via linear programming stability constraints:
    $$\sum_{i \in S} x_i \ge v(S), \quad \forall S \subseteq N$$

### Module 6: Adversarial Stress Testing & Counterfactuals
- **Theoretical Basis:** Algorithmic Collusion, Adversarial Shading, and Market Resilience.
- **Features:**
  - Bidding ring collusion vulnerability: Simulates buyer cartels coordinating bid shading to reduce platform revenue, paired with algorithmic reserve price defense mechanisms.
  - Multi-Agent Q-Learning algorithmic tacit collusion: Autonomous pricing agents learning supra-competitive pricing above static Nash equilibrium without explicit communication.

---

## 💻 Installation & Setup

RideGT uses [`uv`](https://docs.astral.sh/uv/) for high-speed, reproducible Python package management (compatible with Python 3.11+).

### 1. Clone the repository
```bash
git clone https://github.com/your-username/RideGT.git
cd RideGT
```

### 2. Install dependencies with `uv`
```bash
# Install uv if you haven't already
pip install uv

# Sync environment and install project dependencies
uv sync
```

Alternatively, install using standard `pip`:
```bash
pip install -e .
```

---

## 🚀 Running the Dashboard

Launch the interactive multi-page Streamlit application:

```bash
uv run streamlit run src/ridegt/dashboard/Dashboard.py
```

The application will start locally at `http://localhost:8501`. Use the responsive sidebar scenario controller to dynamically tune global parameters (demand volumes, fleet capacities, operating costs, price elasticities, and discount factors) and observe real-time system responses across all 9 analytical modules.

---

## 🧪 Running Test Suite

RideGT includes an automated unit test suite with 33 tests verifying convergence, equilibrium existence, and mathematical correctness across all solvers:

```bash
# Run complete test suite
uv run pytest

# Run with test coverage report
uv run pytest --cov=ridegt
```

---

## 📁 Project Directory Layout

```
RideGT/
├── pyproject.toml                     # Project packaging & dependencies
├── README.md                          # Main project documentation
├── PROCEDURE.md                       # Comprehensive implementation guide & math spec
├── src/
│   └── ridegt/
│       ├── domain/                    # Core economic & network entities
│       │   ├── models.py              # Fleet, Zone, Market, and Scenario configs
│       │   ├── demand.py              # Cross-elastic spatial demand & bimatrix generator
│       │   └── network.py             # BPR link latency & urban road network graph
│       ├── solvers/                   # Pure analytical & numerical game solvers
│       │   ├── matrix.py              # Module 1A: IESDS, Support Enumeration, LP
│       │   ├── tree.py                # Module 1B: Extensive Form Game Tree & SPNE
│       │   ├── congestion.py          # Module 1C: Frank-Wolfe Wardrop UE, SO & PoA
│       │   ├── repeated.py            # Module 2A: Folk Theorem & Security Bounds
│       │   ├── triggers.py            # Module 2B: Grim Trigger & Delta Heatmap
│       │   ├── learning.py            # Module 3: Regret Matching & Fictitious Play
│       │   ├── bayesian.py            # Module 4: VCG Auctions & Pigouvian Tolls
│       │   ├── coalitional.py         # Module 5: Shapley Value & Core LP
│       │   └── adversarial.py         # Module 6: Bidding Rings & Q-Collusion
│       ├── viz/                       # Visualizations & Plotly styling
│       │   └── themes.py              # Dark/light theme resilient chart styles
│       └── dashboard/                 # Streamlit UI Layer
│           ├── Dashboard.py           # Main dashboard landing page
│           ├── state.py               # Reactive city scenario state controller
│           └── pages/                 # Multi-page interactive modules
│               ├── 1_Fare_and_Zone_Game.py
│               ├── 2_Surge_Pricing_Tree.py
│               ├── 3_Road_Network_PoA.py
│               ├── 4_Folk_Theorem.py
│               ├── 5_Trigger_Strategies.py
│               ├── 6_Multi_Agent_Learning.py
│               ├── 7_Auctions_and_Tolls.py
│               ├── 8_Carpool_Coalitions.py
│               └── 9_Adversarial_Stress.py
└── tests/                             # Unit tests for all modules (33 tests)
    ├── test_domain.py
    ├── test_module1a.py
    ├── test_module1b.py
    ├── test_module1c.py
    ├── test_module2a.py
    ├── test_module2b.py
    ├── test_module3.py
    ├── test_module4.py
    ├── test_module5.py
    └── test_module6.py
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
