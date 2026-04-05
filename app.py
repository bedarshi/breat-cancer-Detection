import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Neural Oncology – Breast Cancer Prediction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load custom CSS ───────────────────────────────────────────
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Load model & scaler ───────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

# ── Feature names ─────────────────────────────────────────────
FEATURE_NAMES = [
    "Radius Mean",       "Texture Mean",      "Perimeter Mean",
    "Area Mean",         "Smoothness Mean",    "Compactness Mean",
    "Concavity Mean",    "Concave Pts Mean",   "Symmetry Mean",
    "Fractal Dim Mean",  "Radius SE",          "Texture SE",
    "Perimeter SE",      "Area SE",            "Smoothness SE",
    "Compactness SE",    "Concavity SE",       "Concave Pts SE",
    "Symmetry SE",       "Fractal Dim SE",     "Radius Worst",
    "Texture Worst",     "Perimeter Worst",    "Area Worst",
    "Smoothness Worst",  "Compactness Worst",  "Concavity Worst",
    "Concave Pts Worst", "Symmetry Worst",     "Fractal Dim Worst",
]

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="header">
  <div class="title-3d">Neural Oncology</div>
  <div class="subtitle">BREAST CANCER PREDICTION SYSTEM</div>
  <div class="divider"></div>
</div>
""", unsafe_allow_html=True)

# ── Input Section ─────────────────────────────────────────────
st.markdown('<div class="section-label">⬡ Diagnostic Input — 30 Biomarkers</div>', unsafe_allow_html=True)

features = []
cols_per_row = 5
rows = [FEATURE_NAMES[i:i+cols_per_row] for i in range(0, 30, cols_per_row)]

for row_names in rows:
    cols = st.columns(cols_per_row)
    for col, name in zip(cols, row_names):
        with col:
            val = st.number_input(name, value=0.0, step=0.001, format="%.4f", key=name)
            features.append(val)

st.markdown("<br>", unsafe_allow_html=True)

# ── Predict Button ────────────────────────────────────────────
predict_clicked = st.button("⬡  RUN NEURAL ANALYSIS  ⬡", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────
if predict_clicked:
    data        = np.array(features).reshape(1, -1)
    data_scaled = scaler.transform(data)
    prediction  = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0]

    is_malignant = prediction == 1
    prob_m = probability[1]
    prob_b = probability[0]

    st.markdown("<br>", unsafe_allow_html=True)

    # Result banner
    if is_malignant:
        st.markdown(f"""
        <div class="result-box malignant">
          <div class="result-icon">⚠</div>
          <div class="result-title">MALIGNANT DETECTED</div>
          <div class="result-prob">Confidence: {prob_m*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box benign">
          <div class="result-icon">✓</div>
          <div class="result-title">BENIGN — CLEAR</div>
          <div class="result-prob">Confidence: {prob_b*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────
    col_pie, col_bar = st.columns(2)

    danger_color = "#ff2244"
    safe_color   = "#00ff88"
    accent_color = "#4488ff"
    bg_color     = "#0a0f28"

    # Pie chart
    with col_pie:
        st.markdown('<div class="chart-title">PROBABILITY DISTRIBUTION</div>', unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(4, 4), facecolor=bg_color)
        ax1.set_facecolor(bg_color)

        sizes  = [prob_b, prob_m]
        colors = [safe_color, danger_color]
        wedge_props = {"linewidth": 2, "edgecolor": bg_color}

        wedges, _ = ax1.pie(
            sizes, colors=colors, startangle=90,
            wedgeprops=wedge_props,
            radius=1.0,
        )
        # Donut hole
        centre_circle = plt.Circle((0, 0), 0.55, fc=bg_color)
        ax1.add_artist(centre_circle)

        label_color = danger_color if is_malignant else safe_color
        pct = f"{prob_m*100:.1f}%" if is_malignant else f"{prob_b*100:.1f}%"
        ax1.text(0, 0, pct, ha="center", va="center",
                 fontsize=16, fontweight="bold", color=label_color,
                 fontfamily="monospace")

        b_patch = mpatches.Patch(color=safe_color,   label=f"Benign {prob_b*100:.1f}%")
        m_patch = mpatches.Patch(color=danger_color, label=f"Malignant {prob_m*100:.1f}%")
        legend = ax1.legend(handles=[b_patch, m_patch], loc="lower center",
                            bbox_to_anchor=(0.5, -0.12), ncol=2,
                            frameon=False, fontsize=8,
                            labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    # Bar chart
    with col_bar:
        st.markdown('<div class="chart-title">FEATURE VALUES OVERVIEW</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(5, 4), facecolor=bg_color)
        ax2.set_facecolor(bg_color)

        bar_color = danger_color if is_malignant else safe_color
        x = np.arange(30)
        bars = ax2.bar(x, features, color=bar_color, alpha=0.85, width=0.7)

        ax2.set_xlim(-0.5, 29.5)
        ax2.set_xlabel("Feature Index", color="#6090cc", fontsize=8)
        ax2.set_ylabel("Value", color="#6090cc", fontsize=8)
        ax2.tick_params(colors="#6090cc", labelsize=7)
        for spine in ax2.spines.values():
            spine.set_edgecolor("#1a2560")

        ax2.set_xticks(x[::5])
        ax2.set_xticklabels([str(i+1) for i in x[::5]], color="#6090cc")
        ax2.yaxis.label.set_color("#6090cc")

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">⬡ Feature Summary</div>', unsafe_allow_html=True)

    # Feature table
    summary_cols = st.columns(5)
    for i, (name, val) in enumerate(zip(FEATURE_NAMES, features)):
        with summary_cols[i % 5]:
            color = danger_color if is_malignant else safe_color
            st.markdown(f"""
            <div class="feat-card">
              <div class="feat-name">{name}</div>
              <div class="feat-val" style="color:{color}">{val:.4f}</div>
            </div>
            """, unsafe_allow_html=True)