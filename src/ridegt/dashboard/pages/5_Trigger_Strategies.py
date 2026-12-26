"""Module 2B Streamlit Page: Trigger Strategies, Augmented Stage Game, and Delta* Heatmap."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.domain.demand import generate_bimatrix_game
from ridegt.solvers.repeated import compute_folk_theorem_geometry
from ridegt.solvers.triggers import TriggerStrategySolver
from ridegt.solvers.matrix import solve_support_enumeration
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR

init_session_state()
render_city_scenario_sidebar()

st.title("Module 2B: Trigger Strategies & δ* Patience Heatmap")
st.markdown(
    """
    **Strategic Tension:** Enforcing collusion via Grim Trigger automata with Nash reversion or Minimax punishment.
    Computes the minimum discount factor $\\delta^*$ required to prevent one-shot deviations across a **50x50 grid**.
    """
)

# Use 3x3 stage game
fares = [16.0, 22.0, 28.0]
actions = [("Downtown", f) for f in fares]

ua, ub = generate_bimatrix_game(
    st.session_state.fleet_A,
    st.session_state.fleet_B,
    actions,
    actions,
    st.session_state.zones,
    st.session_state.market_params,
)

eqs = solve_support_enumeration(ua, ub)
stage_nash = [(e.payoff_A, e.payoff_B) for e in eqs]
geom = compute_folk_theorem_geometry(ua, ub, stage_nash_payoffs=stage_nash)

punishment_mode = st.radio("Punishment Baseline (e)", ["Nash Reversion (Stage NE)", "Minimax Floor (μ)"])
e_punish = stage_nash[0] if "Nash" in punishment_mode and stage_nash else (geom.security_bounds.mixed_mu_A, geom.security_bounds.mixed_mu_B)

solver = TriggerStrategySolver(ua, ub, punishment_e=e_punish)

col1, col2 = st.columns(2)
with col1:
    delta_val = st.slider("Market Discount Factor (δ)", 0.10, 0.99, 0.75, step=0.01)
with col2:
    dev_round = st.slider("One-Shot Defection Round", 2, 20, 8)

tab1, tab2 = st.tabs(["🗺️ 50x50 δ* Patience Heatmap", "📈 Discounted Payoff Trajectories"])

with tab1:
    st.markdown("#### Heatmap of Minimum Patience Threshold $\\delta^*(v)$ over $V^*$")
    if len(geom.individually_rational_vertices) >= 3:
        grid = solver.generate_delta_star_heatmap(geom.individually_rational_vertices, grid_size=40)
        
        fig_h = go.Figure(data=go.Heatmap(
            z=grid.delta_star,
            x=grid.grid_X[0, :],
            y=grid.grid_Y[:, 0],
            colorscale="Viridis",
            colorbar=dict(title="Min δ*"),
            zmin=0.0,
            zmax=1.0,
        ))
        fig_h.update_layout(xaxis_title="Fleet A Payoff ($)", yaxis_title="Fleet B Payoff ($)")
        apply_ridegt_theme(fig_h, "50x50 Discretized Patience Heatmap over V*")
        st.plotly_chart(fig_h, use_container_width=True)
    else:
        st.warning("Individually rational set V* has insufficient area for heatmap interpolation.")

with tab2:
    st.markdown("#### Dynamic Simulation: Cooperation vs. Defection + Punishment")
    # Simulate on top-right pure profile (collusive high fare)
    sim = solver.simulate_payoff_streams(action_profile=(2, 2), delta=delta_val, rounds=30, deviation_round=dev_round)

    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(x=sim.rounds, y=sim.coop_discounted_A, mode="lines", name="Cooperation Stream (Fleet A)", line=dict(color=PRIMARY_COLOR, width=3)))
    fig_s.add_trace(go.Scatter(x=sim.rounds, y=sim.dev_discounted_A, mode="lines", name="Defection + Punishment Stream (Fleet A)", line=dict(color=SECONDARY_COLOR, width=3, dash="dash")))

    fig_s.add_vline(x=dev_round, line_dash="dot", annotation_text="Defection Round")
    fig_s.update_layout(xaxis_title="Round t", yaxis_title="Discounted Running Payoff ($)")
    apply_ridegt_theme(fig_s, f"Discounted Payoffs under δ = {delta_val}")
    st.plotly_chart(fig_s, use_container_width=True)

    d_star = solver.compute_delta_star_pure((2, 2))
    if delta_val >= d_star:
        st.success(f"✅ **Collusion is Self-Enforcing:** Current δ ({delta_val:.2f}) ≥ δ* ({d_star:.2f}). No one-shot deviation is profitable.")
    else:
        st.error(f"❌ **Collusion Collapses:** Current δ ({delta_val:.2f}) < δ* ({d_star:.2f}). Fleet A profits by defecting at round {dev_round}.")
