"""Module 3 Streamlit Page: Multi-Agent Learning Dynamics (Fictitious Play & Regret Matching)."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.domain.demand import generate_bimatrix_game
from ridegt.solvers.learning import MultiAgentLearningSimulator
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR

init_session_state()
render_city_scenario_sidebar()

st.title("Module 3: Multi-Agent Learning Dynamics")
st.markdown(
    """
    **Strategic Tension:** Adaptive fleets learning repeated fare competition over thousands of rounds.
    Visualizes **empirical strategy trajectories**, verifies **external regret decay ($O(1/\\sqrt{T})$)**, 
    and contrasts convergence vs. cyclic fare dynamics.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    rounds_T = st.slider("Simulation Rounds (T)", 1000, 10000, 5000, step=1000)
with col2:
    algo_choice = st.selectbox("Learning Algorithm", ["Fictitious Play", "Regret Matching"])
with col3:
    capacity_regime = st.selectbox("Capacity Regime", ["Ample Capacity (Convergent)", "Tight Capacity (Edgeworth Cycles)"])

# Setup stage game
if "Ample" in capacity_regime:
    st.session_state.fleet_A.capacity = 1200.0
    st.session_state.fleet_B.capacity = 1200.0
else:
    st.session_state.fleet_A.capacity = 450.0
    st.session_state.fleet_B.capacity = 450.0

fares = [18.0, 24.0, 30.0]
actions = [("Downtown", f) for f in fares]
action_labels = [f"${f:.0f}" for f in fares]

ua, ub = generate_bimatrix_game(
    st.session_state.fleet_A,
    st.session_state.fleet_B,
    actions,
    actions,
    st.session_state.zones,
    st.session_state.market_params,
)

sim = MultiAgentLearningSimulator(ua, ub)
if algo_choice == "Fictitious Play":
    res = sim.simulate_fictitious_play(T=rounds_T)
else:
    res = sim.simulate_regret_matching(T=rounds_T)

m1, m2, m3 = st.columns(3)
m1.metric("Fleet A Final Regret", f"{res.average_regret_A[-1]:.4f}")
m2.metric("Fleet B Final Regret", f"{res.average_regret_B[-1]:.4f}")
m3.metric("Regime Outcome", "Converged" if res.converged else "Persistent Cycling")

tab1, tab2 = st.tabs(["📉 External Regret Decay (O(1/√T))", "🔄 Empirical Strategy Trajectories"])

with tab1:
    st.markdown("#### Average External Regret Decay Over Time")
    fig_r = go.Figure()
    sample_idx = np.linspace(0, rounds_T - 1, 300, dtype=int)
    r_sub = res.rounds[sample_idx]

    fig_r.add_trace(go.Scatter(x=r_sub, y=res.average_regret_A[sample_idx], mode="lines", name="Fleet A Average Regret", line=dict(color=PRIMARY_COLOR, width=2.5)))
    fig_r.add_trace(go.Scatter(x=r_sub, y=res.average_regret_B[sample_idx], mode="lines", name="Fleet B Average Regret", line=dict(color=SECONDARY_COLOR, width=2.5)))

    # Theoretical O(1/sqrt(t)) bound
    theory_decay = 1.0 / np.sqrt(r_sub) * max(res.average_regret_A[10], 1.0)
    fig_r.add_trace(go.Scatter(x=r_sub, y=theory_decay, mode="lines", name="O(1/√T) Benchmark", line=dict(color="#9CA3AF", dash="dash")))

    fig_r.update_layout(xaxis_title="Round t", yaxis_title="Average External Regret")
    apply_ridegt_theme(fig_r, f"{algo_choice}: Regret Convergence")
    st.plotly_chart(fig_r, use_container_width=True)

with tab2:
    st.markdown("#### Evolution of Fleet A's Empirical Fare Distribution")
    fig_s = go.Figure()
    colors = ["#3B82F6", "#10B981", "#F59E0B"]
    for k in range(len(action_labels)):
        fig_s.add_trace(go.Scatter(
            x=r_sub,
            y=res.strategy_history_A[sample_idx, k],
            mode="lines",
            name=f"Fare {action_labels[k]}",
            line=dict(color=colors[k % len(colors)], width=2),
        ))

    fig_s.update_layout(xaxis_title="Round t", yaxis_title="Empirical Choice Probability")
    apply_ridegt_theme(fig_s, "Fleet A Strategy Distribution Trajectory")
    st.plotly_chart(fig_s, use_container_width=True)
