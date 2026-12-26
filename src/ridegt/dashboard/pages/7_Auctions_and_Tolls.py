"""Module 4 Streamlit Page: Bayesian Auctions, VCG Truthfulness, and Pigouvian Tolls."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.solvers.bayesian import BayesianMechanismSolver
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_GREEN

init_session_state()
render_city_scenario_sidebar()

st.title("Module 4: Mechanism Design & Central Control")
st.markdown(
    """
    **Strategic Tension:** Eliciting private willingness-to-pay truthfully for scarce ride capacity, 
    and eliminating the **Price of Anarchy** on the transportation network via **Pigouvian tolls**.
    """
)

tab1, tab2 = st.tabs(["🏛️ VCG Auction & Truthfulness (DSIC)", "🛣️ Corrective Pigouvian Tolls (PoA → 1.0)"])

with tab1:
    st.markdown("#### Truthful Multi-Agent Vehicle Allocation (VCG Mechanism)")
    c1, c2 = st.columns(2)
    with c1:
        num_riders = st.slider("Competing Commuters (N)", 5, 20, 8)
        num_cars = st.slider("Scarce Vehicles (k)", 1, 10, 3)
    with c2:
        true_val = st.slider("Agent 1 True Valuation ($ θ_1)", 15.0, 45.0, 30.0, step=1.0)

    solver = BayesianMechanismSolver(num_riders=num_riders, num_cars=num_cars)

    # Fixed other bids for demonstration
    rng = np.random.default_rng(42)
    other_types = rng.uniform(10.0, 45.0, size=num_riders - 1)

    misreports, utilities = solver.evaluate_dsic_misreport_grid(
        agent_idx=0,
        true_theta=true_val,
        other_types=other_types,
        num_grid_points=50,
    )

    fig_dsic = go.Figure()
    fig_dsic.add_trace(go.Scatter(
        x=misreports,
        y=utilities,
        mode="lines+markers",
        name="Agent 1 Expected Utility",
        line=dict(color=PRIMARY_COLOR, width=3),
    ))
    fig_dsic.add_vline(x=true_val, line_dash="dash", line_color=ACCENT_GREEN, annotation_text=f"True θ_1 = ${true_val:.1f}")

    fig_dsic.update_layout(xaxis_title="Reported Bid ($ θ̂_1)", yaxis_title="Realized Utility ($ u_1)")
    apply_ridegt_theme(fig_dsic, "DSIC Verification: Utility Peaked at Truthful Report")
    st.plotly_chart(fig_dsic, use_container_width=True)

    st.info("💡 **Incentive Compatibility:** Under VCG, reporting any bid higher or lower than your true valuation yields $\le$ utility than bidding truthfully.")

with tab2:
    st.markdown("#### Regulatory Pigouvian Tolls Eliminating Congestion Externality")
    commuter_load = st.slider("Highway Demand (d veh/hr)", 1000.0, 4000.0, 2500.0, step=100.0)
    toll_res = BayesianMechanismSolver.compute_pigouvian_tolls(st.session_state.road_network, demand=commuter_load)

    m1, m2, m3 = st.columns(3)
    m1.metric("Original Selfish PoA", f"{toll_res.original_poa:.3f}")
    m2.metric("PoA Under Optimal Tolls", f"{toll_res.tolled_poa:.3f}")
    m3.metric("System Delay Saved", f"{toll_res.ue_travel_time - toll_res.so_travel_time:,.0f} veh-min")

    st.markdown("##### Link-by-Link Marginal Cost Tolls $\\tau_e = x_e^{SO} \\cdot t'_e(x_e^{SO})$")
    links_labels = [f"Link {i} ({l.source}→{l.target})" for i, l in enumerate(st.session_state.road_network.links)]
    
    fig_t = go.Figure(data=[go.Bar(x=links_labels, y=toll_res.tolls, marker_color=PRIMARY_COLOR)])
    fig_t.update_layout(xaxis_title="Road Network Links", yaxis_title="Optimal Toll ($ or min)")
    apply_ridegt_theme(fig_t, "Pigouvian Congestion Toll by Link")
    st.plotly_chart(fig_t, use_container_width=True)
