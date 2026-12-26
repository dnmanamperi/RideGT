"""Module 6 Streamlit Page: Adversarial Stress-Testing & Q-Learning Collusion."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.domain.demand import generate_bimatrix_game
from ridegt.solvers.adversarial import AdversarialStressSimulator
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_GREEN

init_session_state()
render_city_scenario_sidebar()

st.title("Module 6: Adversarial Stress-Testing & RL Collusion")
st.markdown(
    """
    **Strategic Tension:** Testing market mechanism robustness against **bidding ring cartels** 
    and probing whether **autonomous Q-learning algorithms** inadvertently discover tacit collusion.
    """
)

tab1, tab2 = st.tabs(["🏴‍☠️ Bidding Ring Cartel & Reserve Defense", "🤖 Q-Learning Tacit Collusion Dynamics"])

with tab1:
    st.markdown("#### Bidding Ring Attack on Vehicle Auction (Module 4 Stress Test)")
    c1, c2, c3 = st.columns(3)
    with c1:
        n_riders = st.slider("Total Auction Bidders (N)", 6, 20, 10)
        n_cars = st.slider("Scarce Vehicles (k)", 1, 6, 3)
    with c2:
        ring_k = st.slider("Collusive Ring Size", 2, n_riders - 1, 5)
    with c3:
        reserve_p = st.slider("Platform Defense Reserve Price ($ r)", 10.0, 35.0, 20.0, step=1.0)

    ring_res = AdversarialStressSimulator.simulate_bidding_ring_attack(
        num_riders=n_riders,
        num_cars=n_cars,
        ring_size=ring_k,
        reserve_price=reserve_p,
        num_trials=1000,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Competitive Revenue", f"${ring_res.competitive_revenue:.2f}")
    m2.metric("Collusive Revenue (Attack)", f"${ring_res.collusive_revenue:.2f}", delta=f"-{ring_res.revenue_loss_percent:.1f}%")
    m3.metric("Defended Revenue (Reserve Price)", f"${ring_res.defended_revenue:.2f}")

    fig_bar = go.Figure(data=[
        go.Bar(
            x=["Truthful Bidding", "Ring Shill Attack", "Protected with Reserve Price"],
            y=[ring_res.competitive_revenue, ring_res.collusive_revenue, ring_res.defended_revenue],
            marker_color=[ACCENT_GREEN, SECONDARY_COLOR, PRIMARY_COLOR],
        )
    ])
    fig_bar.update_layout(yaxis_title="Platform Revenue ($)")
    apply_ridegt_theme(fig_bar, "Auction Revenue: Vulnerability vs. Defense")
    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.markdown("#### Algorithmic Tacit Collusion via Tabular Q-Learning (Calvano et al. 2020)")
    q_episodes = st.slider("Training Episodes", 1000, 8000, 3000, step=500)

    fares = [16.0, 22.0, 28.0]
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

    sim = AdversarialStressSimulator(ua, ub)
    q_res = sim.simulate_q_learning_collusion(episodes=q_episodes)

    q_m1, q_m2 = st.columns(2)
    q_m1.metric("Collusion Index (0=Comp, 1=Monopoly)", f"{q_res.collusion_index:.2f}")
    q_m2.metric("Long-Run Outcome", "Tacit Collusion Learned" if q_res.reached_tacit_collusion else "Competitive Pricing")

    # Plot moving average of chosen fare indices
    window = 100
    kernel = np.ones(window) / window
    smooth_A = np.convolve(q_res.average_price_A, kernel, mode="valid")
    smooth_B = np.convolve(q_res.average_price_B, kernel, mode="valid")
    ep_range = np.arange(window, q_episodes + 1)

    fig_q = go.Figure()
    fig_q.add_trace(go.Scatter(x=ep_range, y=smooth_A, mode="lines", name="Fleet A Smoothed Action Choice", line=dict(color=PRIMARY_COLOR, width=2.5)))
    fig_q.add_trace(go.Scatter(x=ep_range, y=smooth_B, mode="lines", name="Fleet B Smoothed Action Choice", line=dict(color=SECONDARY_COLOR, width=2.5)))

    fig_q.update_layout(
        xaxis_title="Learning Episode",
        yaxis_title="Action Index (0=Low Fare, 2=High Collusive Fare)",
        yaxis=dict(tickvals=[0, 1, 2], ticktext=action_labels),
    )
    apply_ridegt_theme(fig_q, "Autonomous Q-Agents Pricing Trajectory")
    st.plotly_chart(fig_q, use_container_width=True)
