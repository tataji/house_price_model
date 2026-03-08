"""
app.py — Streamlit UI
======================
Responsible for:
  - Page config & CSS
  - Sidebar inputs
  - Rendering charts and HTML components
  - Zero ML / data logic — delegates everything to data.py, model.py, charts.py

Run with:
    pip install streamlit scikit-learn pandas numpy plotly
    streamlit run app.py
"""

import streamlit as st

from data  import generate_data, compute_price_factors, size_vs_price_curve, neighborhood_premium_table
from model import train_models, predict, get_residuals, get_scatter_sample, MODEL_COLORS, MODEL_DESCRIPTIONS
from charts import (
    price_gauge,
    actual_vs_predicted,
    rmse_comparison,
    residuals_histogram,
    feature_importance_chart,
    size_vs_price_chart,
    neighborhood_effect_chart,
    price_distribution_chart,
)

# ─── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="HouseValAI — ML Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    :root {
        --bg:#0a0e1a; --panel:#0f1628; --card:#141d35; --border:#1e2d50;
        --accent:#3b82f6; --accent2:#06b6d4; --accent3:#8b5cf6;
        --gold:#f59e0b; --green:#10b981; --red:#ef4444;
        --text:#e2e8f0; --muted:#64748b;
    }
    .stApp { background-color:#0a0e1a; }
    .block-container { padding:1.5rem 2rem; }

    [data-testid="stSidebar"] { background-color:#0f1628 !important; border-right:1px solid #1e2d50; }
    [data-testid="stSidebar"] * { color:#e2e8f0 !important; }

    .price-hero {
        background:linear-gradient(135deg,#0f1e3d,#0a1628);
        border:1px solid #3b82f644; border-radius:20px; padding:36px; text-align:center;
    }
    .price-value {
        font-size:56px; font-weight:900; font-family:monospace;
        background:linear-gradient(135deg,#3b82f6,#06b6d4);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        background-clip:text; letter-spacing:-2px;
    }
    .section-title { color:#e2e8f0; font-size:18px; font-weight:700; margin-bottom:4px; }
    .section-sub   { color:#64748b; font-size:13px; margin-bottom:20px; }

    .model-card { background:#141d35; border:2px solid #1e2d50; border-radius:14px; padding:20px; margin-bottom:8px; }
    .model-card.selected { border-color:#3b82f6; background:linear-gradient(135deg,#3b82f622,#3b82f608); }

    .factor-row {
        display:flex; justify-content:space-between; align-items:center;
        padding:8px 14px; background:#141d35; border-radius:8px; margin-bottom:6px;
    }

    .stTabs [data-baseweb="tab-list"] { background:#141d35; border-radius:12px; padding:4px; gap:4px; }
    .stTabs [data-baseweb="tab"]      { background:transparent; border-radius:8px; color:#64748b !important; font-weight:600; }
    .stTabs [aria-selected="true"]    { background:#3b82f6 !important; color:white !important; }

    .stSlider label { color:#94a3b8 !important; font-size:13px !important; }
    .element-container, .stMarkdown { background:transparent !important; }

    div[data-testid="metric-container"] { background:#141d35; border:1px solid #1e2d50; border-radius:12px; padding:14px 18px; }
    div[data-testid="metric-container"] label { color:#64748b !important; font-size:11px !important; }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] { color:#3b82f6 !important; font-family:monospace; }

    .js-plotly-plot { border-radius:12px; }
</style>
""", unsafe_allow_html=True)


# ─── Cached resource loaders ───────────────────────────────────────────────────

@st.cache_resource
def load_trained_models():
    return train_models(n_samples=2000)

@st.cache_data
def load_full_dataset():
    return generate_data()


# ─── Helpers ───────────────────────────────────────────────────────────────────

def fmt_price(v: float) -> str:
    return f"${v:,.0f}"

def _section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


# ─── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple:
    """Render all sidebar controls; return (house_dict, model_name)."""
    with st.sidebar:
        st.markdown("## 🏡 Property Details")
        st.markdown("<hr style='border-color:#1e2d50'>", unsafe_allow_html=True)

        house = dict(
            sqft               = st.slider("📐 Square Footage",        400,  6000, 2000, 50),
            bedrooms           = st.slider("🛏 Bedrooms",                1,     6,    3,  1),
            bathrooms          = st.slider("🚿 Bathrooms",             1.0,   5.0,  2.0, 0.5),
            age                = st.slider("📅 House Age (years)",       0,    80,   15,  1),
            garage             = st.slider("🚗 Garage Spaces",           0,     3,    2,  1),
            neighborhood_score = st.slider("⭐ Neighborhood Score (1–5)", 1,     5,    3,  1),
            distance_to_center = st.slider("🗺 Distance to City (km)",  0.5,  30.0, 10.0, 0.5),
            school_rating      = st.slider("🎓 School Rating (1–10)",   1.0,  10.0,  7.0, 0.5),
        )

        st.markdown("<hr style='border-color:#1e2d50'>", unsafe_allow_html=True)
        model_name = st.selectbox(
            "🤖 Prediction Model",
            ["Linear Regression", "Random Forest", "Gradient Boosting"],
        )

    return house, model_name


# ─── Tab renderers ─────────────────────────────────────────────────────────────

def render_predict_tab(house: dict, model_name: str, trained) -> None:
    pred = predict(trained, house, model_name)
    low, high = pred * 0.93, pred * 1.07

    # Price hero
    st.markdown(f"""
    <div class="price-hero">
        <div style="color:#64748b;font-size:13px;letter-spacing:3px;text-transform:uppercase;margin-bottom:10px">
            Estimated Market Value · {model_name}
        </div>
        <div class="price-value">{fmt_price(pred)}</div>
        <div style="color:#64748b;font-size:14px;margin-top:10px">
            Range&nbsp;&nbsp;
            <span style="color:#10b981;font-weight:700">{fmt_price(low)}</span>
            &nbsp;–&nbsp;
            <span style="color:#f59e0b;font-weight:700">{fmt_price(high)}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Key metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Square Feet",   f"{house['sqft']:,} sq ft")
    c2.metric("Bed / Bath",    f"{house['bedrooms']}bd / {house['bathrooms']}ba")
    c3.metric("Year Built",    f"{2025 - house['age']}",   f"{house['age']} years old")
    c4.metric("School Rating", f"{house['school_rating']}/10", f"Neighborhood: {house['neighborhood_score']}/5")

    st.markdown("<br>", unsafe_allow_html=True)

    # Factor breakdown
    _section("💡 Price Factor Breakdown", "How each feature contributes to the estimated price")

    factors = compute_price_factors(house)
    col_a, col_b = st.columns(2)
    for i, f in enumerate(factors):
        color = "#10b981" if f["value"] >= 0 else "#ef4444"
        sign  = "+" if f["value"] >= 0 else ""
        html  = f"""
        <div class="factor-row">
            <span style="color:#94a3b8;font-size:13px">{f['icon']} {f['label']}</span>
            <span style="color:{color};font-family:monospace;font-weight:700;font-size:13px">
                {sign}{fmt_price(f['value'])}
            </span>
        </div>"""
        (col_a if i % 2 == 0 else col_b).markdown(html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Gauge
    st.plotly_chart(price_gauge(pred), use_container_width=True)


def render_models_tab(model_name: str, trained) -> None:
    _section("🤖 Model Performance Comparison",
             "Trained on 1,600 samples · Evaluated on 400 test samples")

    # Model cards
    cols = st.columns(3)
    for col, (name, m) in zip(cols, trained.metrics.items()):
        selected_cls = "selected" if name == model_name else ""
        col.markdown(f"""
        <div class="model-card {selected_cls}">
            <div style="color:#e2e8f0;font-weight:700;font-size:15px;margin-bottom:4px">{name}</div>
            <div style="color:#64748b;font-size:11px;margin-bottom:16px">{MODEL_DESCRIPTIONS[name]}</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px">
                <div style="background:#0a0e1a;border-radius:8px;padding:10px;text-align:center">
                    <div style="color:#64748b;font-size:10px;letter-spacing:1px">R² SCORE</div>
                    <div style="color:{m.color};font-size:22px;font-weight:900;font-family:monospace">{m.r2}</div>
                </div>
                <div style="background:#0a0e1a;border-radius:8px;padding:10px;text-align:center">
                    <div style="color:#64748b;font-size:10px;letter-spacing:1px">MAE</div>
                    <div style="color:#e2e8f0;font-size:18px;font-weight:700;font-family:monospace">${m.mae/1000:.1f}k</div>
                </div>
            </div>
            <div style="height:6px;background:#0a0e1a;border-radius:3px;overflow:hidden">
                <div style="height:100%;width:{m.r2*100:.1f}%;background:linear-gradient(90deg,{m.color},{m.color}88);border-radius:3px"></div>
            </div>
            <div style="text-align:right;color:#64748b;font-size:11px;margin-top:4px">{m.r2*100:.1f}% accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Scatter + RMSE
    col_l, col_r = st.columns(2)

    with col_l:
        _section("Actual vs Predicted")
        sample = get_scatter_sample(trained.eval_df, model_name)
        st.plotly_chart(actual_vs_predicted(sample, model_name), use_container_width=True)

    with col_r:
        _section("RMSE Comparison")
        st.plotly_chart(rmse_comparison(trained.metrics), use_container_width=True)

    # Residuals
    _section("Residuals Distribution")
    residuals = get_residuals(trained.eval_df, model_name)
    st.plotly_chart(residuals_histogram(residuals, model_name), use_container_width=True)


def render_analysis_tab(trained) -> None:
    # Feature importance
    _section("🌲 Feature Importance (Gradient Boosting)", "What drives house prices the most")
    st.plotly_chart(feature_importance_chart(trained.feature_importance), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Size vs price & neighborhood
    col_l, col_r = st.columns(2)

    with col_l:
        _section("📐 Size vs Price")
        st.plotly_chart(size_vs_price_chart(size_vs_price_curve()), use_container_width=True)

    with col_r:
        _section("🏘 Neighborhood Effect")
        st.plotly_chart(neighborhood_effect_chart(neighborhood_premium_table()), use_container_width=True)

    # Dataset stats
    st.markdown("<br>", unsafe_allow_html=True)
    _section("📋 Dataset Overview")
    dc1, dc2, dc3, dc4, dc5, dc6 = st.columns(6)
    dc1.metric("Total Samples", "2,000")
    dc2.metric("Train Split",   "80%",   "1,600 samples")
    dc3.metric("Test Split",    "20%",   "400 samples")
    dc4.metric("Features",      "8",     "Input variables")
    dc5.metric("Avg Price",     "$327k", "Dataset mean")
    dc6.metric("Best R²",       "0.985", "Linear Regression")

    # Price distribution
    st.markdown("<br>", unsafe_allow_html=True)
    _section("💰 Price Distribution in Dataset")
    df_full = load_full_dataset()
    st.plotly_chart(price_distribution_chart(df_full["price"]), use_container_width=True)


# ─── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:14px;margin-bottom:8px">
        <div style="background:linear-gradient(135deg,#3b82f6,#06b6d4);width:50px;height:50px;
                    border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:26px">🏠</div>
        <div>
            <div style="font-size:26px;font-weight:900;color:#e2e8f0;letter-spacing:-0.5px">
                HouseVal<span style="color:#3b82f6">AI</span>
            </div>
            <div style="color:#64748b;font-size:13px">Machine Learning House Price Predictor</div>
        </div>
    </div>
    <hr style="border-color:#1e2d50;margin:0 0 20px 0">
    """, unsafe_allow_html=True)

    with st.spinner("⚙️ Training ML models on 2,000 properties…"):
        trained = load_trained_models()

    house, model_name = render_sidebar()

    tab1, tab2, tab3 = st.tabs(["🎯  Predict", "📊  Models", "🔍  Analysis"])
    with tab1: render_predict_tab(house, model_name, trained)
    with tab2: render_models_tab(model_name, trained)
    with tab3: render_analysis_tab(trained)


if __name__ == "__main__":
    main()
