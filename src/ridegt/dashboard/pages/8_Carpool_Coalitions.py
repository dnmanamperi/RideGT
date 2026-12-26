"""Module 5 Streamlit Page: Coalitional Carpool Game, Core LP, and Exact vs. Monte Carlo Shapley."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.solvers.coalitional import CarpoolCoalitionSolver
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_GREEN

init_session_state()
render_city_scenario_sidebar()

st.title("Module 5: Coalitional Game Theory & The Shapley Value")
st.markdown(
    """
    **Strategic Tension:** Fair, stable cost sharing among commuters forming carpools along a common travel corridor.
    Tests **Core non-emptiness** via Linear Programming and evaluates the **Exact ($O(2^N)$)** vs. **Monte Carlo** Shapley Value.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    num_commuters = st.slider("Commuter Cohort (N)", 6, 12, 8)
with col2:
    car_cap = st.slider("Shared Vehicle Capacity", 2, 6, 4)
with col3:
    solo_fare = st.slider("Solo Ride Fare ($)", 15.0, 40.0, 25.0, step=1.0)
    pool_cost = st.slider("Pooled Vehicle Cost ($)", 25.0, 60.0, 35.0, step=1.0)

solver = CarpoolCoalitionSolver(
    num_agents=num_commuters,
    vehicle_capacity=car_cap,
    solo_fare=solo_fare,
    pooled_vehicle_cost=pool_cost,
)

tab1, tab2 = st.tabs(["⚖️ The Core Feasibility LP", "💎 Exact vs. Monte Carlo Shapley Value"])

with tab1:
    st.markdown("#### Testing Core Non-Emptiness with $2^N - 1$ Coalitional Rationality Constraints")
    core_res = solver.solve_core_lp()

    m1, m2, m3 = st.columns(3)
    m1.metric("Grand Coalition Savings v(N)", f"${core_res.grand_coalition_value:.2f}")
    m2.metric("Subsets Checked (2^N - 1)", f"{core_res.num_coalitions_tested:,}")
    m3.metric("Core Stability", "Non-Empty (Stable)" if core_res.is_core_non_empty else "Empty (Unstable)")

    if core_res.is_core_non_empty:
        st.success("✅ **The Core is Non-Empty:** There exists an imputation vector such that no sub-coalition of riders has an incentive to defect.")
        st.write("**Sample Core Imputation (Fare Savings Allocated to Each Rider):**")
        st.write([f"Rider {i+1}: ${x:.2f}" for i, x in enumerate(core_res.sample_core_imputation)])
    else:
        st.error("❌ **The Core is Empty:** Sub-coalitions can always achieve higher savings on their own, destabilizing the grand carpool.")

with tab2:
    st.markdown("#### Fair Cost Attribution: Exact ($O(2^N)$) vs. Monte Carlo Estimator")
    mc_perms = st.slider("Monte Carlo Sampled Permutations", 500, 5000, 2000, step=500)
    
    comp_res = solver.compare_exact_and_monte_carlo(num_permutations=mc_perms)

    riders_labels = [f"Rider {i+1}" for i in range(num_commuters)]
    fig_s = go.Figure()

    if comp_res.exact_shapley is not None:
        fig_s.add_trace(go.Bar(x=riders_labels, y=comp_res.exact_shapley, name=f"Exact O(2^N) ({comp_res.exact_runtime_seconds*1000:.1f}ms)", marker_color=PRIMARY_COLOR))
    fig_s.add_trace(go.Bar(x=riders_labels, y=comp_res.mc_shapley, name=f"Monte Carlo Estimator ({comp_res.mc_runtime_seconds*1000:.1f}ms)", marker_color=ACCENT_GREEN))

    fig_s.update_layout(barmode="group", xaxis_title="Commuter Agents", yaxis_title="Allocated Fare Savings ($)")
    apply_ridegt_theme(fig_s, f"Shapley Value Allocation (N={num_commuters})")
    st.plotly_chart(fig_s, use_container_width=True)

    if comp_res.max_absolute_error is not None:
        st.caption(f"Max Absolute Estimation Error across riders: **${comp_res.max_absolute_error:.3f}**")
