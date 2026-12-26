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
    with st.container(border=True):
        st.markdown("#### 🎮 Module 1A: Fare & Zone Game")
        st.caption("IESDS, Support Enumeration, Payoff Envelopes, and Zero-Sum LP.")
        st.page_link("pages/1_Fare_and_Zone_Game.py", label="Open Module 1A", icon="👉")
with col2:
    with st.container(border=True):
        st.markdown("#### 🌳 Module 1B: Surge Pricing Tree")
        st.caption("3-Stage Game Tree with Imperfect Information Sets and SPNE.")
        st.page_link("pages/2_Surge_Pricing_Tree.py", label="Open Module 1B", icon="👉")
with col3:
    with st.container(border=True):
        st.markdown("#### 🚦 Module 1C: Road Network & PoA")
        st.caption("Wardrop Equilibrium, Social Optimum, Price of Anarchy, and Braess's Paradox.")
        st.page_link("pages/3_Road_Network_PoA.py", label="Open Module 1C", icon="👉")

col4, col5, col6 = st.columns(3)
with col4:
    with st.container(border=True):
        st.markdown("#### 🔄 Module 2A: Folk Theorem Geometry")
        st.caption("Pure/Mixed Minmax Security Levels ($m_i, \\mu_i$), Feasible ($V$) and IR ($V^*$) Polygons.")
        st.page_link("pages/4_Folk_Theorem.py", label="Open Module 2A", icon="👉")
with col5:
    with st.container(border=True):
        st.markdown("#### ⚡ Module 2B: Trigger Strategies & Heatmap")
        st.caption("Grim Trigger Automaton, $K$-Step Cycles, and 50x50 $\\delta^*$ Patience Heatmap.")
        st.page_link("pages/5_Trigger_Strategies.py", label="Open Module 2B", icon="👉")
with col6:
    with st.container(border=True):
        st.markdown("#### 📈 Module 3-6: Advanced Topics")
        st.caption("Learning (M3), Auctions & Tolls (M4), Coalitions (M5), and Stress Tests (M6).")
        st.page_link("pages/6_Multi_Agent_Learning.py", label="Open Learning (M3)", icon="👉")

st.markdown("---")
st.markdown("👈 **Select a page from the sidebar to inspect interactive simulations and solvers.**")
