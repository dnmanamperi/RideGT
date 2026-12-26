"""Module 2A Streamlit Page: Repeated Game Geometry, Security Bounds, and Folk Theorem."""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar
from ridegt.domain.demand import generate_bimatrix_game
from ridegt.solvers.repeated import compute_folk_theorem_geometry
from ridegt.solvers.matrix import solve_support_enumeration
from ridegt.viz.themes import apply_ridegt_theme, PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_GREEN

init_session_state()
render_city_scenario_sidebar()

st.title("Module 2A: Repeated Game Geometry & Folk Theorem")
st.markdown(
    """
    **Strategic Tension:** Can repeated interactions sustain tacit fare collusion?
    Computes pure ($m_i$) and mixed ($\mu_i$) minmax security floors, the **Feasible Set $V$**, 
    and the **Individually Rational Folk Theorem Region $V^*$**.
    """
)

game_preset = st.radio("Select Stage Game Preset", ["3x3 Fare War (Single Zone)", "4x4 Zone & Fare Competition (2 Zones x 2 Fares)"])

if "3x3" in game_preset:
    fares = [16.0, 22.0, 28.0]
    actions_A = [("Downtown", f) for f in fares]
    actions_B = [("Downtown", f) for f in fares]
else:
    fares = [18.0, 26.0]
    actions_A = [(z, f) for z in ["Downtown", "Airport"] for f in fares]
    actions_B = [(z, f) for z in ["Downtown", "Airport"] for f in fares]

ua, ub = generate_bimatrix_game(
    st.session_state.fleet_A,
    st.session_state.fleet_B,
    actions_A,
    actions_B,
    st.session_state.zones,
    st.session_state.market_params,
)

eqs = solve_support_enumeration(ua, ub)
stage_nash = [(e.payoff_A, e.payoff_B) for e in eqs]

geom = compute_folk_theorem_geometry(ua, ub, stage_nash_payoffs=stage_nash)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fleet A Pure Minmax (mA)", f"${geom.security_bounds.pure_m_A:,.1f}")
c2.metric("Fleet A Mixed Minmax (μA)", f"${geom.security_bounds.mixed_mu_A:,.1f}")
c3.metric("Fleet B Pure Minmax (mB)", f"${geom.security_bounds.pure_m_B:,.1f}")
c4.metric("Fleet B Mixed Minmax (μB)", f"${geom.security_bounds.mixed_mu_B:,.1f}")

st.markdown("#### Feasible & Individually Rational Folk Theorem Polygon")

fig = go.Figure()

# Pure outcome points
px = [p[0] for p in geom.pure_payoffs]
py = [p[1] for p in geom.pure_payoffs]
fig.add_trace(go.Scatter(x=px, y=py, mode="markers", marker=dict(size=9, color="#475569"), name="Pure Payoff Profiles"))

# Feasible Polygon V
if len(geom.feasible_hull_vertices) > 0:
    vh_x = list(geom.feasible_hull_vertices[:, 0]) + [geom.feasible_hull_vertices[0, 0]]
    vh_y = list(geom.feasible_hull_vertices[:, 1]) + [geom.feasible_hull_vertices[0, 1]]
    fig.add_trace(go.Scatter(x=vh_x, y=vh_y, mode="lines", fill="toself", fillcolor="rgba(148, 163, 184, 0.2)", line=dict(color="#64748B", dash="dash"), name="Feasible Set (V)"))

# Individually Rational Polygon V*
if len(geom.individually_rational_vertices) > 0:
    ir_x = list(geom.individually_rational_vertices[:, 0]) + [geom.individually_rational_vertices[0, 0]]
    ir_y = list(geom.individually_rational_vertices[:, 1]) + [geom.individually_rational_vertices[0, 1]]
    fig.add_trace(go.Scatter(x=ir_x, y=ir_y, mode="lines", fill="toself", fillcolor="rgba(34, 197, 94, 0.35)", line=dict(color=ACCENT_GREEN, width=3), name="Folk Theorem Set (V*)"))

# Minmax floor crosshair
fig.add_vline(x=geom.security_bounds.mixed_mu_A, line_dash="dot", line_color=PRIMARY_COLOR, annotation_text="μA")
fig.add_hline(y=geom.security_bounds.mixed_mu_B, line_dash="dot", line_color=SECONDARY_COLOR, annotation_text="μB")

# Stage Nash equilibria
for sn in stage_nash:
    fig.add_trace(go.Scatter(x=[sn[0]], y=[sn[1]], mode="markers", marker=dict(size=12, color="#E11D48", symbol="star"), name="Stage Nash Equilibrium"))

fig.update_layout(xaxis_title="Fleet A Payoff ($)", yaxis_title="Fleet B Payoff ($)")
apply_ridegt_theme(fig, "Feasible (V) & Individually Rational (V*) Payoff Spaces")
st.plotly_chart(fig, use_container_width=True)
