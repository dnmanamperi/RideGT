"""Module 1B Streamlit Page: Extensive Form Game Tree and SPNE Solver."""

import streamlit as st
import pandas as pd
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.solvers.tree import SurgePricingGameTree

init_session_state()
render_city_scenario_sidebar()

st.title("Module 1B: Surge Pricing Tree & SPNE Solver")
st.markdown(
    """
    **Strategic Tension:** Sequential surge pricing commitment by the platform ($P$), entry/exit decision 
    by the rival fleet ($R$), followed by a simultaneous driver bonus vs. fare undercutting subgame.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    entry_cost = st.slider("Rival Entry Cost ($ F)", 200.0, 3000.0, 1000.0, step=100.0)
    bonus_cost = st.slider("Driver Bonus Cost ($ w)", 1.0, 10.0, 3.5, step=0.5)
with col2:
    undercut_frac = st.slider("Rival Undercutting Fraction (η)", 0.05, 0.35, 0.15, step=0.05)
    quality_shift = st.slider("Driver Bonus Quality Shift (ϑ)", 0.2, 2.0, 0.8, step=0.1)
with col3:
    surge_levels = st.multiselect("Active Surge Multipliers (s in S)", [1.0, 1.25, 1.5, 1.75, 2.0], default=[1.0, 1.5, 2.0])

if len(surge_levels) == 0:
    surge_levels = [1.0, 1.5, 2.0]

tree_game = SurgePricingGameTree(
    surge_multipliers=surge_levels,
    entry_cost=entry_cost,
    bonus_cost=bonus_cost,
    bonus_quality_shift=quality_shift,
    undercut_fraction=undercut_frac,
    platform_cap=st.session_state.fleet_A.capacity,
    rival_cap=st.session_state.fleet_B.capacity,
    platform_cost=st.session_state.fleet_A.cost_per_ride,
    rival_cost=st.session_state.fleet_B.cost_per_ride,
    params=st.session_state.market_params,
)

st.subheader("Subgame Perfect Nash Equilibrium (SPNE) Analysis")
spne_list = tree_game.solve_spne()
spne = spne_list[0]

st.success(
    f"**Equilibrium Path:** `{' ➔ '.join(spne.equilibrium_path)}`  \n"
    f"**Expected Payoffs:** Platform = **${spne.expected_payoffs[0]:.2f}**, Rival = **${spne.expected_payoffs[1]:.2f}**"
)

st.markdown("#### Embedded Stage 3 Subgame Matrices Across Surge Levels")
tabs = st.tabs([f"Surge s = {s}" for s in surge_levels])
for idx, s in enumerate(surge_levels):
    with tabs[idx]:
        # Evaluate payoffs at this surge
        payoffs_matrix_P = [
            [tree_game._compute_terminal_payoffs(s, "In", b="Bonus", g="Undercut")[0], tree_game._compute_terminal_payoffs(s, "In", b="Bonus", g="Match")[0]],
            [tree_game._compute_terminal_payoffs(s, "In", b="None", g="Undercut")[0], tree_game._compute_terminal_payoffs(s, "In", b="None", g="Match")[0]],
        ]
        payoffs_matrix_R = [
            [tree_game._compute_terminal_payoffs(s, "In", b="Bonus", g="Undercut")[1], tree_game._compute_terminal_payoffs(s, "In", b="Bonus", g="Match")[1]],
            [tree_game._compute_terminal_payoffs(s, "In", b="None", g="Undercut")[1], tree_game._compute_terminal_payoffs(s, "In", b="None", g="Match")[1]],
        ]

        df_P = pd.DataFrame(payoffs_matrix_P, index=["Bonus", "None"], columns=["Undercut", "Match"]).round(1)
        df_R = pd.DataFrame(payoffs_matrix_R, index=["Bonus", "None"], columns=["Undercut", "Match"]).round(1)

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Platform Profits ($)**")
            st.dataframe(df_P)
        with c2:
            st.write("**Rival Profits ($)**")
            st.dataframe(df_R)
        
        opt_p = tree_game._compute_terminal_payoffs(s, "Out")
        st.caption(f"If Rival chooses **Out**: Platform Monopoly Profit = ${opt_p[0]:.2f}, Rival = $0.00")
