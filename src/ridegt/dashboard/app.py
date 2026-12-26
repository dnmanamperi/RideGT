"""RideGT: Game-Theoretic Simulation Dashboard for an Urban Ride-Sharing Ecosystem."""

from __future__ import annotations
import streamlit as st
from ridegt.dashboard.state import init_session_state, render_city_scenario_sidebar

st.set_page_config(
    page_title="RideGT - Urban Mobility Game-Theoretic Simulation",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
render_city_scenario_sidebar()

st.title("🚖 RideGT: Urban Ride-Sharing Game-Theoretic Simulation")
st.markdown(
    """
    **A unified computational engine for simulating strategic multi-agent competition, network congestion, 
    repeated collusion, and regulatory mechanisms in urban ride-sharing.**
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.info("### 🎮 Module 1A: Fare & Zone Game\nIESDS, Support Enumeration, Payoff Envelopes, and Zero-Sum LP.")
with col2:
    st.info("### 🌳 Module 1B: Surge Pricing Tree\n3-Stage Game Tree with Imperfect Information Sets and SPNE.")
with col3:
    st.info("### 🚦 Module 1C: Road Network & PoA\nWardrop Equilibrium, Social Optimum, Price of Anarchy, and Braess's Paradox.")

col4, col5, col6 = st.columns(3)
with col4:
    st.success("### 🔄 Module 2A: Folk Theorem Geometry\nPure/Mixed Minmax Security Levels ($m_i, \\mu_i$), Feasible ($V$) and IR ($V^*$) Polygons.")
with col5:
    st.success("### ⚡ Module 2B: Trigger Strategies & Heatmap\nGrim Trigger Automaton, $K$-Step Cycles, and 50x50 $\\delta^*$ Patience Heatmap.")
with col6:
    st.warning("### 📈 Phase 2: Rolling Topics\nMulti-Agent Learning (M3), Bayesian VCG & Pigouvian Tolls (M4), Coalitions (M5), and Stress Tests (M6).")

st.markdown("---")
st.markdown("👈 **Select a page from the sidebar to inspect interactive simulations and solvers.**")
