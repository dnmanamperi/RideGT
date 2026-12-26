"""Module 1A Streamlit Page: Fare and Zone Game, IESDS, Support Enumeration, and Envelopes."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.domain.demand import generate_bimatrix_game
from ridegt.solvers.matrix import solve_iesds, solve_support_enumeration, solve_zero_sum_lp
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR

init_session_state()
render_city_scenario_sidebar()

st.title("Module 1A: Normal Form, IESDS & Nash Solvers")
st.markdown(
    """
    **Strategic Tension:** Simultaneous fare and zone competition between a driver marketplace (Fleet A) 
    and an autonomous robotaxi fleet (Fleet B). All payoffs are derived strictly from the **demand system (Eqs. 1 & 2)**.
    """
)

st.subheader("1. Configure Action Spaces")
col1, col2 = st.columns(2)
with col1:
    selected_zones = st.multiselect("Active Staging Zones (|Z| in 1..3)", ["Downtown", "Airport", "Suburb"], default=["Downtown", "Airport"])
with col2:
    num_fares = st.slider("Evenly Spaced Fares per Zone (|P| in 2..4)", 2, 4, 2)
    min_fare = st.slider("Minimum Fare ($)", 12.0, 20.0, 16.0)
    max_fare = st.slider("Maximum Fare ($)", 22.0, 35.0, 28.0)

fares = np.linspace(min_fare, max_fare, num_fares)
actions_A = [(z, f) for z in selected_zones for f in fares]
actions_B = [(z, f) for z in selected_zones for f in fares]
action_labels = [f"{z} (${f:.1f})" for z, f in actions_A]

ua, ub = generate_bimatrix_game(
    st.session_state.fleet_A,
    st.session_state.fleet_B,
    actions_A,
    actions_B,
    st.session_state.zones,
    st.session_state.market_params,
)

st.markdown(f"**Generated Bimatrix Scale:** {len(actions_A)} × {len(actions_B)} actions")

tab1, tab2, tab3 = st.tabs(["📊 Payoff Bimatrix & IESDS", "🎯 Nash Equilibria", "📈 Payoff Envelopes"])

with tab1:
    st.markdown("#### Payoff Matrices $(U_A, U_B)$")
    df_A = pd.DataFrame(ua, index=action_labels, columns=action_labels).round(1)
    df_B = pd.DataFrame(ub, index=action_labels, columns=action_labels).round(1)
    
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Fleet A Net Profits ($)**")
        st.dataframe(df_A)
    with c2:
        st.write("**Fleet B Net Profits ($)**")
        st.dataframe(df_B)

    st.markdown("#### Iterated Elimination of Strictly Dominated Strategies (IESDS)")
    iesds_res = solve_iesds(ua, ub)
    if len(iesds_res.history) == 0:
        st.info("No actions are strictly dominated by pure or mixed strategies.")
    else:
        for step in iesds_res.history:
            p_name = "Fleet A" if step.player == 0 else "Fleet B"
            act_name = action_labels[step.original_index]
            st.warning(f"**{p_name}** action `{act_name}` eliminated (dominated by {step.dominated_by}).")
        st.success(f"Reduced game dimensions: {iesds_res.reduced_A.shape[0]} × {iesds_res.reduced_A.shape[1]}")

with tab2:
    st.markdown("#### Support Enumeration (Pure & Mixed Nash Equilibria)")
    eqs = solve_support_enumeration(ua, ub)
    st.write(f"Found **{len(eqs)}** Nash equilibrium profile(s):")
    for idx, eq in enumerate(eqs, 1):
        mode = "Pure" if eq.is_pure else "Mixed"
        st.markdown(f"**Equilibrium #{idx} ({mode}):**")
        st.write(f"- Fleet A Expected Profit: **${eq.payoff_A:.2f}** | Fleet B Expected Profit: **${eq.payoff_B:.2f}**")
        if eq.is_pure:
            a_idx = eq.support_A[0]
            b_idx = eq.support_B[0]
            st.write(f"- Action Profile: Fleet A plays `{action_labels[a_idx]}`, Fleet B plays `{action_labels[b_idx]}`")
        else:
            st.write(f"- Fleet A Mixed Support: `{[(action_labels[i], round(eq.p[i], 3)) for i in eq.support_A]}`")
            st.write(f"- Fleet B Mixed Support: `{[(action_labels[j], round(eq.q[j], 3)) for j in eq.support_B]}`")

with tab3:
    st.markdown("#### 2D Expected Payoff Envelopes")
    # If 2x2 or projecting first two strategies
    prob_range = np.linspace(0.0, 1.0, 100)
    fig = go.Figure()
    for col in range(min(4, ua.shape[1])):
        payoff_line = prob_range * ua[0, col] + (1 - prob_range) * ua[1 if ua.shape[0] > 1 else 0, col]
        fig.add_trace(go.Scatter(x=prob_range, y=payoff_line, mode="lines", name=f"Rival Plays {action_labels[col]}"))

    fig.update_layout(xaxis_title="Fleet A Probability x on Action 1", yaxis_title="Expected Payoff ($)")
    apply_ridegt_theme(fig, "2D Payoff Envelope against Rival Pure Actions")
    st.plotly_chart(fig, use_container_width=True)
