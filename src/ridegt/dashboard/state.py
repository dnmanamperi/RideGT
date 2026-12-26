"""Reactive session state and shared city scenario manager for Streamlit."""

from __future__ import annotations
import streamlit as st
from ridegt.domain.models import FleetConfig, MarketParameters, ZoneConfig
from ridegt.domain.network import UrbanRoadNetwork


def init_session_state() -> None:
    """Initialize shared city scenario and parameter controllers."""
    if "zones" not in st.session_state:
        st.session_state.zones = {
            "Downtown": ZoneConfig(name="Downtown", base_demand=1400.0, reference_fare=20.0),
            "Airport": ZoneConfig(name="Airport", base_demand=1000.0, reference_fare=25.0),
            "Suburb": ZoneConfig(name="Suburb", base_demand=800.0, reference_fare=18.0),
        }

    if "fleet_A" not in st.session_state:
        st.session_state.fleet_A = FleetConfig(
            name="Fleet A (Uber-like)",
            capacity=850.0,
            cost_per_ride=8.0,
            fixed_cost_per_cap=1.0,
        )

    if "fleet_B" not in st.session_state:
        st.session_state.fleet_B = FleetConfig(
            name="Fleet B (Waymo-like)",
            capacity=750.0,
            cost_per_ride=6.5,
            fixed_cost_per_cap=1.5,
        )

    if "market_params" not in st.session_state:
        st.session_state.market_params = MarketParameters(
            price_sensitivity=0.15,
            market_elasticity=0.35,
            spillover_rate=0.60,
            reference_fare=20.0,
        )

    if "road_network" not in st.session_state:
        st.session_state.road_network = UrbanRoadNetwork(bridge_capacity=1200.0)


def render_city_scenario_sidebar() -> None:
    """Render shared city-scenario controls in Streamlit sidebar."""
    st.sidebar.title("🌆 RideGT City Scenario")
    st.sidebar.markdown("**Global Urban Economic Parameters**")

    # Demand & Elasticity
    with st.sidebar.expander("📊 Market Demand & Elasticity", expanded=False):
        d_down = st.slider("Downtown Demand (dz)", 500, 3000, 1400, step=100)
        st.session_state.zones["Downtown"].base_demand = float(d_down)

        p_sens = st.slider("Price Sensitivity (λ)", 0.05, 0.50, 0.15, step=0.01)
        st.session_state.market_params.price_sensitivity = float(p_sens)

        beta = st.slider("Market Elasticity (β)", 0.0, 1.0, 0.35, step=0.05)
        st.session_state.market_params.market_elasticity = float(beta)

        spill = st.slider("Spillover Share (ρ)", 0.0, 1.0, 0.60, step=0.05)
        st.session_state.market_params.spillover_rate = float(spill)

    # Fleet Capacities & Costs
    with st.sidebar.expander("🚖 Fleet Specs (Uber vs. Waymo)", expanded=False):
        cap_A = st.slider("Fleet A Capacity (K_A)", 300, 2000, 850, step=50)
        st.session_state.fleet_A.capacity = float(cap_A)

        cost_A = st.slider("Fleet A Cost/Ride (c_A)", 3.0, 15.0, 8.0, step=0.5)
        st.session_state.fleet_A.cost_per_ride = float(cost_A)

        cap_B = st.slider("Fleet B Capacity (K_B)", 300, 2000, 750, step=50)
        st.session_state.fleet_B.capacity = float(cap_B)

        cost_B = st.slider("Fleet B Cost/Ride (c_B)", 3.0, 15.0, 6.5, step=0.5)
        st.session_state.fleet_B.cost_per_ride = float(cost_B)
