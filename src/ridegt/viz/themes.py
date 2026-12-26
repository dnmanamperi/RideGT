"""RideGT Plotly Chart Styling and Theme Definitions."""

from __future__ import annotations
import plotly.graph_objects as go

# Consistent RideGT Palette
PRIMARY_COLOR = "#2563EB"    # Tech Blue (Fleet A / Platform)
SECONDARY_COLOR = "#DC2626"  # Robotaxi Red (Fleet B / Rival)
ACCENT_GREEN = "#16A34A"     # Folk Theorem V* Green / Social Optimum
MUTED_GRAY = "#6B7280"       # Neutral grid / baseline
BG_DARK = "#0F172A"          # Deep Slate


def apply_ridegt_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent styling across all RideGT interactive plots with dark & light theme resilience."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=16, family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"),
        ),
        margin=dict(l=50, r=40, t=60, b=50),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0, 0, 0, 0)",
        ),
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif"),
    )
    return fig
