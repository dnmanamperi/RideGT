"""Module 1C Streamlit Page: Road Network, Price of Anarchy, and Braess's Paradox."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.solvers.congestion import NetworkCongestionSolver
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_GREEN

init_session_state()
render_city_scenario_sidebar()

st.title("Module 1C: Road Network, Congestion & Price of Anarchy")
st.markdown(
    """
    **Strategic Tension:** Selfish traffic routing among drivers travelling from Airport ($O$) to Downtown ($D$).
    Compares the **Selfish Wardrop User Equilibrium** against the **Social Optimum** and demonstrates **Braess's Paradox**.
    """
)

col1, col2 = st.columns(2)
with col1:
    travel_demand = st.slider("Airport-to-Downtown Vehicle Demand (d veh/hr)", 500.0, 4500.0, 2500.0, step=100.0)
with col2:
    bridge_cap = st.slider("Cross-Bridge Link Capacity (cb)", 0.0, 3000.0, 1200.0, step=100.0)

network = st.session_state.road_network
network.set_bridge_capacity(bridge_cap)
solver = NetworkCongestionSolver(network)

poa_res = solver.compute_price_of_anarchy(travel_demand)

m1, m2, m3 = st.columns(3)
m1.metric("Wardrop UE Total Travel Time", f"{poa_res.ue_result.total_travel_time:,.0f} veh-min")
m2.metric("Social Optimum Total Travel Time", f"{poa_res.so_result.total_travel_time:,.0f} veh-min")
m3.metric("Price of Anarchy (PoA)", f"{poa_res.price_of_anarchy:.3f}")

tab1, tab2 = st.tabs(["📉 Price of Anarchy vs. Load", "🌉 Braess's Paradox Analysis"])

with tab1:
    st.markdown("#### Price of Anarchy Curve across Varying System Load")
    demands = np.linspace(500.0, 4000.0, 15)
    poa_curve = []
    for d in demands:
        res = solver.compute_price_of_anarchy(d)
        poa_curve.append(res.price_of_anarchy)

    fig_poa = go.Figure()
    fig_poa.add_trace(go.Scatter(x=demands, y=poa_curve, mode="lines+markers", name="Empirical PoA", line=dict(color=PRIMARY_COLOR, width=3)))
    fig_poa.add_trace(go.Scatter(x=demands, y=[2.15]*len(demands), mode="lines", name="Roughgarden BPR Bound (β=4)", line=dict(color=SECONDARY_COLOR, dash="dash")))

    fig_poa.update_layout(xaxis_title="Commuter Vehicle Demand (d)", yaxis_title="Price of Anarchy (PoA)")
    apply_ridegt_theme(fig_poa, "Price of Anarchy vs. Commuter Demand")
    st.plotly_chart(fig_poa, use_container_width=True)

with tab2:
    st.markdown("#### Braess's Paradox: Adding Capacity Can Worsen Congestion")
    braess_res = solver.test_braess_paradox(demand=travel_demand)
    
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(
        x=[0.0] + braess_res.bridge_capacities,
        y=[braess_res.travel_times_without_bridge] + braess_res.travel_times_with_bridge,
        mode="lines+markers",
        name="Total Travel Time",
        line=dict(color=SECONDARY_COLOR, width=3),
    ))
    fig_b.add_hline(y=braess_res.travel_times_without_bridge, line_dash="dot", annotation_text="Baseline (No Bridge)")
    fig_b.update_layout(xaxis_title="Bridge Capacity (cb)", yaxis_title="Total System Travel Time (veh-min)")
    apply_ridegt_theme(fig_b, "System Latency vs. Added Bridge Capacity")
    st.plotly_chart(fig_b, use_container_width=True)

    if braess_res.paradox_occurs:
        st.warning(f"⚠️ **Braess's Paradox Detected!** Opening the bridge increases total travel delay by up to **{braess_res.max_latency_increase_percent:.1f}%** due to selfish route divergence.")
    else:
        st.info("No paradoxical congestion observed at this specific demand level.")
