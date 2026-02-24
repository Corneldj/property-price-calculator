"""
Brisbane Western Suburbs - Property Price Predictor
====================================================
Streamlit UI for making predictions using the trained OLS and Neural Network models.
Run:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

SUBURBS = ["KENMORE", "CHAPEL HILL", "KENMORE HILLS", "MOGGILL", "PULLENVALE", "BELLBOWRIE"]

PILLAR_STEPS = {
    "KENMORE": 50000, "CHAPEL HILL": 30000, "MOGGILL": 35000,
    "PULLENVALE": 55000, "KENMORE HILLS": 32000, "BELLBOWRIE": 30000,
}
POOL_VAL = {"KENMORE": 75000, "CHAPEL HILL": 75000, "MOGGILL": 75000,
            "PULLENVALE": 75000, "KENMORE HILLS": 80000, "BELLBOWRIE": 75000}
DECK_VAL = {"KENMORE": 45000, "CHAPEL HILL": 45000, "MOGGILL": 45000,
            "PULLENVALE": 45000, "KENMORE HILLS": 50000, "BELLBOWRIE": 45000}
GRANNY_VAL = {"KENMORE": 185000, "CHAPEL HILL": 185000, "MOGGILL": 185000,
              "PULLENVALE": 225000, "KENMORE HILLS": 200000, "BELLBOWRIE": 185000}
ENSUITE_VAL = {"KENMORE": 25000, "CHAPEL HILL": 25000, "MOGGILL": 25000,
               "PULLENVALE": 25000, "KENMORE HILLS": 28000, "BELLBOWRIE": 25000}
SUBDIV_VAL = {"KENMORE": 350000, "CHAPEL HILL": 350000, "MOGGILL": 350000,
              "PULLENVALE": 350000, "KENMORE HILLS": 100000, "BELLBOWRIE": 200000}
RISK_VALS = {
    "None": 0,
    "Moderate": {"KENMORE": -75000, "CHAPEL HILL": -50000, "MOGGILL": -50000,
                 "PULLENVALE": -75000, "KENMORE HILLS": -50000, "BELLBOWRIE": -50000},
    "High": {"KENMORE": -150000, "CHAPEL HILL": -150000, "MOGGILL": -150000,
             "PULLENVALE": -200000, "KENMORE HILLS": -150000, "BELLBOWRIE": -150000},
}


@st.cache_resource
def load_models():
    ols = joblib.load(os.path.join(MODEL_DIR, "ols_models.pkl"))
    nn = joblib.load(os.path.join(MODEL_DIR, "nn_model.pkl"))
    return ols, nn


def predict_ols(ols_data, suburb, bed, bath, car, land, floor):
    if suburb not in ols_data:
        return None
    info = ols_data[suburb]
    params = info["params"]
    val = params.get("const", 0)
    val += bed * params.get("Bed", 0)
    val += bath * params.get("Bath", 0)
    val += car * params.get("Car", 0)
    val += land * params.get("LandSize", 0)
    if "FloorSize" in params and floor > 0:
        val += floor * params["FloorSize"]
    return val


def predict_nn(nn_data, suburb, bed, bath, car, land, floor):
    feat_vals = [bed, bath, car, land, floor]
    dummy_vals = [1.0 if f"Sub_{suburb}" == name else 0.0
                  for name in nn_data["suburb_dummy_names"]]
    X = np.array([feat_vals + dummy_vals])
    X_scaled = nn_data["x_scaler"].transform(X)
    pred_scaled = nn_data["model"].predict(X_scaled)
    return nn_data["y_scaler"].inverse_transform(pred_scaled.reshape(-1, 1)).ravel()[0]


def qualitative_adjustment(suburb, topo, cond, loc, catch):
    step = PILLAR_STEPS.get(suburb, 35000)
    return ((topo - 5) + (cond - 5) + (loc - 5) + (catch - 5)) * step


def bonus_adjustments(suburb, pool, deck, granny, ensuites, subdiv, risk):
    adj = 0
    if pool:
        adj += POOL_VAL.get(suburb, 75000)
    if deck:
        adj += DECK_VAL.get(suburb, 45000)
    if granny:
        adj += GRANNY_VAL.get(suburb, 185000)
    adj += ensuites * ENSUITE_VAL.get(suburb, 25000)
    if subdiv:
        adj += SUBDIV_VAL.get(suburb, 200000)
    if risk == "Moderate":
        adj += RISK_VALS["Moderate"].get(suburb, -50000)
    elif risk == "High":
        adj += RISK_VALS["High"].get(suburb, -150000)
    return adj


# ── PAGE CONFIG ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Property Price Predictor",
    layout="centered",
)

st.markdown("""
<style>
    .stApp { max-width: 1100px; margin: 0 auto; }
    /* Allow column rows to wrap on smaller screens (phone/tablet) */
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    div[data-testid="column"] { flex: 1 1 280px; min-width: 280px; }

    @media (max-width: 768px) {
        .stApp { padding-left: 0.75rem; padding-right: 0.75rem; }
        div[data-testid="column"] { min-width: 100%; }
    }

    div[data-testid="stMetric"] {
        background-color: #f7f9ff;
        border: 1px solid #d7e2ff;
        border-radius: 8px;
        padding: 12px 16px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Property Price Predictor")
st.caption("Brisbane Western Suburbs  |  Powered by OLS Regression + Neural Network")
st.divider()

if not os.path.exists(os.path.join(MODEL_DIR, "ols_models.pkl")):
    st.error("Models not found. Run `python build_model.py` first to train and save models.")
    st.stop()

ols_data, nn_data = load_models()

# ── INPUT FORM ───────────────────────────────────────────────────────────────

tab_property, tab_qual = st.tabs(["Property details", "Qualitative & bonus features"])

with tab_property:
    st.subheader("Property details")

    suburb = st.selectbox("Suburb", SUBURBS, index=0)

    c1, c2, c3 = st.columns(3)
    with c1:
        bed = st.number_input("Bedrooms", min_value=1, max_value=10, value=4, step=1)
    with c2:
        bath = st.number_input("Bathrooms", min_value=1, max_value=8, value=2, step=1)
    with c3:
        car = st.number_input("Car spaces", min_value=0, max_value=10, value=2, step=1)

    c4, c5 = st.columns(2)
    with c4:
        land = st.number_input("Land size (m2)", min_value=50, max_value=60000, value=650, step=10)
    with c5:
        floor = st.number_input(
            "Floor size (m2)",
            min_value=0,
            max_value=2000,
            value=160,
            step=5,
            help="Set to 0 if unknown",
        )

with tab_qual:
    st.subheader("Qualitative & bonus features")

    c6, c7 = st.columns(2)
    with c6:
        topo = st.slider("Topography (1-10)", 1, 10, 5, help="10 = flat usable yard, 1 = steep slope")
        cond = st.slider("Condition (1-10)", 1, 10, 5, help="10 = new build / luxury reno, 1 = needs work")
    with c7:
        loc = st.slider("Location (1-10)", 1, 10, 5, help="10 = quiet cul-de-sac, 1 = busy road")
        catch = st.slider("School catchment (1-10)", 1, 10, 5, help="10 = prime school zone, 1 = out of zone")

    c8, c9, c10 = st.columns(3)
    with c8:
        pool = st.checkbox("Swimming pool")
        deck = st.checkbox("Deck / outdoor kitchen")
    with c9:
        granny = st.checkbox("Granny flat")
        subdiv = st.checkbox("Subdividable")
    with c10:
        ensuites = st.number_input("Private ensuites", min_value=0, max_value=6, value=0, step=1)
        risk = st.selectbox("Flood/fire risk", ["None", "Moderate", "High"])

# ── PREDICTIONS ──────────────────────────────────────────────────────────────

st.divider()

qual_adj = qualitative_adjustment(suburb, topo, cond, loc, catch)
bonus_adj = bonus_adjustments(suburb, pool, deck, granny, ensuites, subdiv, risk)

ols_base = predict_ols(ols_data, suburb, bed, bath, car, land, floor if floor > 0 else 0)
nn_base = predict_nn(nn_data, suburb, bed, bath, car, land, floor if floor > 0 else 0)

ols_total = (ols_base + qual_adj + bonus_adj) if ols_base else None
nn_total = nn_base + qual_adj + bonus_adj

if ols_total and nn_total:
    blended = 0.5 * ols_total + 0.5 * nn_total
else:
    blended = nn_total

st.subheader("Estimated Property Value")

m1, m2, m3 = st.columns(3)
with m1:
    st.metric(
        "OLS Regression",
        f"${ols_total:,.0f}" if ols_total else "N/A",
        help="Per-suburb linear regression model"
    )
with m2:
    st.metric(
        "Neural Network",
        f"${nn_total:,.0f}",
        help="MLP neural network (128-64-32)"
    )
with m3:
    st.metric(
        "Blended Estimate",
        f"${blended:,.0f}",
        help="50/50 average of OLS and Neural Network"
    )

# Breakdown
with st.expander("View price breakdown"):
    bcol1, bcol2 = st.columns(2)
    with bcol1:
        st.markdown("**OLS Regression**")
        st.write(f"Base prediction (features): ${ols_base:,.0f}" if ols_base else "N/A")
        st.write(f"Qualitative adjustment: ${qual_adj:+,.0f}")
        st.write(f"Bonus features: ${bonus_adj:+,.0f}")
        st.write(f"**Total: ${ols_total:,.0f}**" if ols_total else "N/A")
    with bcol2:
        st.markdown("**Neural Network**")
        st.write(f"Base prediction (features): ${nn_base:,.0f}")
        st.write(f"Qualitative adjustment: ${qual_adj:+,.0f}")
        st.write(f"Bonus features: ${bonus_adj:+,.0f}")
        st.write(f"**Total: ${nn_total:,.0f}**")

    st.caption(
        "The qualitative (Four Pillars) and bonus adjustments are applied equally to both models. "
        "These adjustments capture property-specific qualities not present in the sales data."
    )

st.divider()
st.caption("Models trained on 212 house sales (Aug 2025 - Feb 2026). Run `python build_model.py` to retrain with new data.")
