"""
charts.py — Plotly chart builders
===================================
Responsible for:
  - Building every Plotly Figure used in the app
  - Owning the shared dark-theme layout
  - Zero Streamlit imports — all functions return go.Figure objects
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from model import ModelMetrics, MODEL_COLORS


# ─── Shared dark theme ─────────────────────────────────────────────────────────

_BASE_LAYOUT = dict(
    paper_bgcolor="#0f1628",
    plot_bgcolor="#0a0e1a",
    font=dict(color="#94a3b8", family="monospace"),
    xaxis=dict(gridcolor="#1e2d50", zerolinecolor="#1e2d50"),
    yaxis=dict(gridcolor="#1e2d50", zerolinecolor="#1e2d50"),
    margin=dict(l=10, r=10, t=30, b=10),
)

def _layout(**overrides) -> dict:
    """Merge overrides into the base dark layout."""
    base = dict(_BASE_LAYOUT)
    base.update(overrides)
    return base


# ─── Predict tab ───────────────────────────────────────────────────────────────

def price_gauge(predicted_price: float) -> go.Figure:
    """Gauge chart showing the predicted price on a $50k–$1.5M scale."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_price,
        number={
            "prefix": "$",
            "valueformat": ",.0f",
            "font": {"size": 28, "color": "#3b82f6"},
        },
        gauge={
            "axis": {
                "range": [50_000, 1_500_000],
                "tickcolor": "#64748b",
                "tickfont": {"color": "#64748b"},
                "tickformat": "$,.0f",
            },
            "bar":         {"color": "#3b82f6"},
            "bgcolor":     "#141d35",
            "bordercolor": "#1e2d50",
            "steps": [
                {"range": [50_000,   400_000], "color": "#1e2d50"},
                {"range": [400_000,  800_000], "color": "#1a2a45"},
                {"range": [800_000, 1_500_000], "color": "#162038"},
            ],
            "threshold": {
                "line":  {"color": "#f59e0b", "width": 3},
                "value": predicted_price,
            },
        },
        title={"text": "Price Gauge", "font": {"color": "#64748b", "size": 13}},
    ))
    fig.update_layout(**_layout(height=280))
    return fig


# ─── Models tab ────────────────────────────────────────────────────────────────

def actual_vs_predicted(scatter_sample: pd.DataFrame, model_name: str) -> go.Figure:
    """
    Scatter plot of actual vs predicted prices with a perfect-fit reference line.

    Parameters
    ----------
    scatter_sample : DataFrame with columns ['actual', 'predicted']
    model_name     : used to look up the marker color
    """
    min_v = min(scatter_sample["actual"].min(), scatter_sample["predicted"].min())
    max_v = max(scatter_sample["actual"].max(), scatter_sample["predicted"].max())

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=scatter_sample["actual"],
        y=scatter_sample["predicted"],
        mode="markers",
        marker=dict(
            color=MODEL_COLORS[model_name],
            size=6, opacity=0.7,
            line=dict(color="#ffffff22", width=0.5),
        ),
        name="Predictions",
        hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v, max_v],
        mode="lines",
        line=dict(color="#10b981", dash="dash", width=1.5),
        name="Perfect Fit",
    ))
    fig.update_layout(**_layout(
        height=320,
        xaxis_title="Actual Price",
        yaxis_title="Predicted Price",
        xaxis=dict(**_BASE_LAYOUT["xaxis"], tickformat="$,.0f"),
        yaxis=dict(**_BASE_LAYOUT["yaxis"], tickformat="$,.0f"),
        legend=dict(bgcolor="#141d35", bordercolor="#1e2d50", font=dict(color="#94a3b8")),
    ))
    return fig


def rmse_comparison(metrics: dict[str, ModelMetrics]) -> go.Figure:
    """Grouped bar chart comparing RMSE across models."""
    fig = go.Figure()
    for name, m in metrics.items():
        fig.add_trace(go.Bar(
            x=[name], y=[m.rmse],
            marker_color=m.color,
            name=name,
            text=[f"${m.rmse / 1000:.1f}k"],
            textposition="outside",
            textfont=dict(color="#e2e8f0"),
        ))
    fig.update_layout(**_layout(
        height=320,
        yaxis_title="RMSE ($)",
        yaxis=dict(**_BASE_LAYOUT["yaxis"], tickformat="$,.0f"),
        showlegend=False,
        bargap=0.3,
    ))
    return fig


def residuals_histogram(residuals: pd.Series, model_name: str) -> go.Figure:
    """Histogram of prediction residuals with a zero reference line."""
    fig = go.Figure(go.Histogram(
        x=residuals,
        nbinsx=40,
        marker_color=MODEL_COLORS[model_name],
        opacity=0.8,
        hovertemplate="Residual: $%{x:,.0f}<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#10b981", line_dash="dash", line_width=1.5)
    fig.update_layout(**_layout(
        height=240,
        xaxis_title="Residual (Actual − Predicted)",
        yaxis_title="Count",
        xaxis=dict(**_BASE_LAYOUT["xaxis"], tickformat="$,.0f"),
    ))
    return fig


# ─── Analysis tab ──────────────────────────────────────────────────────────────

_FI_COLORS = [
    "#3b82f6", "#06b6d4", "#8b5cf6", "#f59e0b",
    "#10b981", "#ef4444", "#ec4899", "#84cc16",
]


def feature_importance_chart(fi_series: pd.Series) -> go.Figure:
    """
    Horizontal bar chart of GBR feature importances.

    Parameters
    ----------
    fi_series : pd.Series indexed by feature name, values in [0, 1]
    """
    fi_df = fi_series.reset_index()
    fi_df.columns = ["Feature", "Importance"]
    fi_df["Feature"] = fi_df["Feature"].str.replace("_", " ").str.title()
    fi_df["Pct"] = (fi_df["Importance"] * 100).round(1)

    fig = go.Figure(go.Bar(
        x=fi_df["Pct"],
        y=fi_df["Feature"],
        orientation="h",
        marker_color=_FI_COLORS[: len(fi_df)],
        text=[f"{v}%" for v in fi_df["Pct"]],
        textposition="outside",
        textfont=dict(color="#e2e8f0"),
    ))
    fig.update_layout(**_layout(
        height=340,
        xaxis_title="Importance (%)",
        yaxis=dict(**_BASE_LAYOUT["yaxis"], autorange="reversed"),
    ))
    return fig


def size_vs_price_chart(size_price_df: pd.DataFrame) -> go.Figure:
    """
    Line chart showing price as a function of square footage.

    Parameters
    ----------
    size_price_df : DataFrame with columns ['sqft', 'price']
    """
    fig = go.Figure(go.Scatter(
        x=size_price_df["sqft"],
        y=size_price_df["price"],
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2.5),
        marker=dict(color="#06b6d4", size=5),
        fill="tozeroy",
        fillcolor="#3b82f608",
        hovertemplate="Size: %{x:,} sqft<br>Price: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(**_layout(
        height=280,
        xaxis_title="Square Footage",
        yaxis_title="Price ($)",
        yaxis=dict(**_BASE_LAYOUT["yaxis"], tickformat="$,.0f"),
    ))
    return fig


def neighborhood_effect_chart(nb_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart showing price premium per neighborhood tier.

    Parameters
    ----------
    nb_df : DataFrame with columns ['tier', 'premium']
    """
    nb_colors = ["#64748b", "#8b5cf6", "#06b6d4", "#3b82f6", "#f59e0b"]
    fig = go.Figure(go.Bar(
        x=nb_df["tier"],
        y=nb_df["premium"],
        marker_color=nb_colors[: len(nb_df)],
        text=[f"+${v/1000:.0f}k" for v in nb_df["premium"]],
        textposition="outside",
        textfont=dict(color="#e2e8f0"),
    ))
    fig.update_layout(**_layout(
        height=280,
        yaxis_title="Price Premium ($)",
        yaxis=dict(**_BASE_LAYOUT["yaxis"], tickformat="$,.0f"),
        bargap=0.3,
    ))
    return fig


def price_distribution_chart(prices: pd.Series) -> go.Figure:
    """Histogram of house prices across the full dataset."""
    fig = go.Figure(go.Histogram(
        x=prices,
        nbinsx=60,
        marker_color="#3b82f6",
        opacity=0.8,
        hovertemplate="Price: $%{x:,.0f}<br>Count: %{y}<extra></extra>",
    ))
    fig.update_layout(**_layout(
        height=250,
        xaxis_title="House Price ($)",
        yaxis_title="Count",
        xaxis=dict(**_BASE_LAYOUT["xaxis"], tickformat="$,.0f"),
    ))
    return fig
