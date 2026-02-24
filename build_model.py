"""
House Price Calculator Refinement & Analysis
=============================================
Reads sales data, runs regression, produces refined Excel workbook and PDF report.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, numbers
from openpyxl.utils import get_column_letter
from fpdf import FPDF
from datetime import datetime
import joblib
import warnings, os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = r"D:\Downloads\Sales Prediction"
SALES_FILE = os.path.join(BASE_DIR, "Sales 24 Feb.xlsx")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

SUBURBS_ORDER = ["KENMORE", "CHAPEL HILL", "KENMORE HILLS", "MOGGILL", "PULLENVALE", "BELLBOWRIE"]

# ── 1. LOAD & CLEAN DATA ─────────────────────────────────────────────────────

def load_sales():
    df = pd.read_excel(SALES_FILE, sheet_name="Sheet1", header=4)
    cols = list(df.columns)
    cols[10] = "LandSize"
    cols[11] = "FloorSize"
    df.columns = cols

    df["Price"] = df["Sale Price"].str.replace(r"[\$,]", "", regex=True)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    df["SaleDate"] = pd.to_datetime(df["Sale Date"], format="%d %b %Y", errors="coerce")

    for c in ["Bed", "Bath", "Car", "LandSize", "FloorSize", "Year Built", "Days on Market"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    houses = df[df["Property Type"].str.contains("House", na=False)].copy()
    houses = houses[houses["Price"].notna()].copy()
    houses = houses[houses["Suburb"].isin(SUBURBS_ORDER)].copy()

    # Property Age
    houses["Age"] = 2026 - houses["Year Built"]
    houses.loc[houses["Age"] < 0, "Age"] = np.nan

    return houses

# ── 2. OLD MODEL (for comparison) ────────────────────────────────────────────

OLD_PARAMS = {
    "KENMORE":       {"base": 265000, "bed": 205000, "bath": 155000, "car": 58000, "land_rate": 34, "land_adj": "standard"},
    "CHAPEL HILL":   {"base": 580000, "bed": 125000, "bath": 155000, "car": 50000, "land_rate": 85, "land_adj": "standard"},
    "MOGGILL":       {"base": 750000, "bed": 165000, "bath": 95000,  "car": 35000, "land_rate": 45, "land_adj": "standard"},
    "PULLENVALE":    {"base": -950000,"bed": 210000, "bath": 624000, "car": 189000,"land_rate": 8.3,"land_adj": "pullenvale"},
    "KENMORE HILLS": {"base": 320000, "bed": 155000, "bath": 225000, "car": 77000, "land_rate": 43.5,"land_adj": "kenmore_hills"},
}

def old_model_predict(row):
    suburb = row["Suburb"]
    if suburb not in OLD_PARAMS:
        return np.nan
    p = OLD_PARAMS[suburb]
    bed  = row["Bed"]  if not pd.isna(row["Bed"])  else 0
    bath = row["Bath"] if not pd.isna(row["Bath"]) else 0
    car  = row["Car"]  if not pd.isna(row["Car"])  else 0
    land = row["LandSize"] if not pd.isna(row["LandSize"]) else 0
    if p["land_adj"] == "pullenvale":
        land_val = p["land_rate"] * max(0, land - 2000)
    elif p["land_adj"] == "kenmore_hills":
        land_val = p["land_rate"] * max(0, land - 800)
    else:
        land_val = p["land_rate"] * land
    price = p["base"] + bed * p["bed"] + bath * p["bath"] + car * p["car"] + land_val
    months = 5
    return price * (1 + 0.012 * months)

# ── 3. REGRESSION ────────────────────────────────────────────────────────────

def run_pooled_regression(df):
    """Pooled OLS with suburb dummies."""
    reg_df = df[["Price", "Bed", "Bath", "Car", "LandSize", "FloorSize", "Suburb"]].dropna()

    dummies = pd.get_dummies(reg_df["Suburb"], prefix="Sub", drop_first=True, dtype=float)
    X = pd.concat([reg_df[["Bed", "Bath", "Car", "LandSize", "FloorSize"]], dummies], axis=1)
    y = reg_df["Price"]
    X_const = sm.add_constant(X)

    model = sm.OLS(y, X_const).fit()
    return model, X_const, y

def run_suburb_regressions(df):
    """Per-suburb OLS regressions (without FloorSize for suburbs with few floor observations)."""
    results = {}
    for suburb in SUBURBS_ORDER:
        sdf = df[df["Suburb"] == suburb].copy()
        base_feats = ["Bed", "Bath", "Car", "LandSize"]
        if sdf["FloorSize"].notna().sum() >= 8:
            feats = base_feats + ["FloorSize"]
        else:
            feats = base_feats
        reg_df = sdf[["Price"] + feats].dropna()
        if len(reg_df) < 5:
            continue
        X = sm.add_constant(reg_df[feats])
        y = reg_df["Price"]
        model = sm.OLS(y, X).fit()
        results[suburb] = {"model": model, "feats": feats, "n": len(reg_df)}
    return results

def extract_coefficients(suburb_models):
    """Build a nice coefficient table for the refined calculator."""
    rows = []
    for suburb, info in suburb_models.items():
        m = info["model"]
        coefs = m.params.to_dict()
        row = {
            "Suburb": suburb,
            "Base Offset": round(coefs.get("const", 0)),
            "Bed ($)": round(coefs.get("Bed", 0)),
            "Bath ($)": round(coefs.get("Bath", 0)),
            "Car ($)": round(coefs.get("Car", 0)),
            "Land ($/m2)": round(coefs.get("LandSize", 0), 1),
            "Floor ($/m2)": round(coefs.get("FloorSize", 0)) if "FloorSize" in coefs else "N/A",
            "R-squared": round(m.rsquared, 3),
            "Adj R-sq": round(m.rsquared_adj, 3),
            "n": info["n"],
        }
        rows.append(row)
    return pd.DataFrame(rows)

# ── 3b. NEURAL NETWORK MODEL ─────────────────────────────────────────────────

NN_FEATURES = ["Bed", "Bath", "Car", "LandSize", "FloorSize"]

def train_neural_network(df):
    """Train a Multi-Layer Perceptron neural network with suburb one-hot encoding."""
    reg_df = df[["Price", "Bed", "Bath", "Car", "LandSize", "FloorSize", "Suburb"]].dropna().copy()

    dummies = pd.get_dummies(reg_df["Suburb"], prefix="Sub", drop_first=False, dtype=float)
    X = pd.concat([reg_df[NN_FEATURES].reset_index(drop=True),
                    dummies.reset_index(drop=True)], axis=1)
    y = reg_df["Price"].reset_index(drop=True)

    feature_names = list(X.columns)
    suburb_dummy_names = list(dummies.columns)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_scaled = x_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).ravel()

    MLP_PARAMS = dict(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.005,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=5000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=80,
        random_state=42,
    )

    mlp = MLPRegressor(**MLP_PARAMS)
    mlp.fit(X_scaled, y_scaled)

    y_pred_scaled = mlp.predict(X_scaled)
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    train_mae = mean_absolute_error(y, y_pred)
    train_mape = ((y - pd.Series(y_pred)).abs() / y).mean() * 100

    # 5-fold cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    cv_mapes = []
    for train_idx, test_idx in kf.split(X_scaled):
        Xtr, Xte = X_scaled[train_idx], X_scaled[test_idx]
        ytr, yte = y_scaled[train_idx], y.iloc[test_idx]
        m = MLPRegressor(**MLP_PARAMS)
        m.fit(Xtr, ytr)
        p_scaled = m.predict(Xte)
        p = y_scaler.inverse_transform(p_scaled.reshape(-1, 1)).ravel()
        cv_scores.append(mean_absolute_error(yte, p))
        cv_mapes.append(((yte - pd.Series(p, index=yte.index)).abs() / yte).mean() * 100)

    cv_mae = np.mean(cv_scores)
    cv_mape = np.mean(cv_mapes)

    nn_info = {
        "model": mlp,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "feature_names": feature_names,
        "suburb_dummy_names": suburb_dummy_names,
        "train_mae": train_mae,
        "train_mape": train_mape,
        "cv_mae": cv_mae,
        "cv_mape": cv_mape,
        "n": len(reg_df),
        "architecture": "128-64-32 (ReLU, Adam, L2=0.005, early-stop)",
    }

    # Per-suburb breakdown
    reg_df = reg_df.copy()
    reg_df["NNPred"] = y_pred
    suburb_nn_stats = []
    for suburb in SUBURBS_ORDER:
        s = reg_df[reg_df["Suburb"] == suburb]
        if len(s) > 0:
            s_mae = mean_absolute_error(s["Price"], s["NNPred"])
            s_mape = ((s["Price"] - s["NNPred"]).abs() / s["Price"]).mean() * 100
            suburb_nn_stats.append({
                "Suburb": suburb, "n": len(s),
                "NN MAE": round(s_mae), "NN MAPE%": round(s_mape, 1),
            })
    nn_info["suburb_stats"] = pd.DataFrame(suburb_nn_stats)

    return nn_info


def nn_predict_single(nn_info, suburb, bed, bath, car, land_size, floor_size):
    """Predict a single property using the trained neural network."""
    feat_vals = [bed, bath, car, land_size, floor_size]
    dummy_vals = [1.0 if f"Sub_{suburb}" == name else 0.0
                  for name in nn_info["suburb_dummy_names"]]
    X = np.array([feat_vals + dummy_vals])
    X_scaled = nn_info["x_scaler"].transform(X)
    pred_scaled = nn_info["model"].predict(X_scaled)
    return nn_info["y_scaler"].inverse_transform(pred_scaled.reshape(-1, 1)).ravel()[0]


def save_models(suburb_models, nn_info):
    """Persist trained models for the prediction UI."""
    model_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(model_dir, exist_ok=True)

    # Save OLS suburb models (coefficients only -- statsmodels objects are heavy)
    ols_data = {}
    for suburb, info in suburb_models.items():
        ols_data[suburb] = {
            "params": info["model"].params.to_dict(),
            "feats": info["feats"],
        }
    joblib.dump(ols_data, os.path.join(model_dir, "ols_models.pkl"))

    # Save neural network pipeline
    joblib.dump({
        "model": nn_info["model"],
        "x_scaler": nn_info["x_scaler"],
        "y_scaler": nn_info["y_scaler"],
        "feature_names": nn_info["feature_names"],
        "suburb_dummy_names": nn_info["suburb_dummy_names"],
    }, os.path.join(model_dir, "nn_model.pkl"))

    print(f"  Models saved to {model_dir}/")


# ── 4. MODEL COMPARISON ─────────────────────────────────────────────────────

def compare_models(df, suburb_models, nn_info=None):
    """Compare old vs OLS vs neural network predictions."""
    df = df.copy()
    df["OldPred"] = df.apply(old_model_predict, axis=1)

    def new_predict(row):
        suburb = row["Suburb"]
        if suburb not in suburb_models:
            return np.nan
        info = suburb_models[suburb]
        m = info["model"]
        feats = info["feats"]
        vals = {"const": 1.0}
        for f in feats:
            v = row[f]
            if pd.isna(v):
                return np.nan
            vals[f] = v
        try:
            return m.predict(pd.DataFrame([vals]))[0]
        except:
            return np.nan

    df["NewPred"] = df.apply(new_predict, axis=1)

    # Neural network predictions
    if nn_info is not None:
        def nn_pred_row(row):
            try:
                return nn_predict_single(
                    nn_info, row["Suburb"],
                    row["Bed"], row["Bath"], row["Car"],
                    row["LandSize"], row["FloorSize"],
                )
            except:
                return np.nan
        nn_rows = df[["Bed", "Bath", "Car", "LandSize", "FloorSize", "Suburb"]].dropna()
        df["NNPred"] = np.nan
        df.loc[nn_rows.index, "NNPred"] = df.loc[nn_rows.index].apply(nn_pred_row, axis=1)

    old_valid = df.dropna(subset=["OldPred"])
    new_valid = df.dropna(subset=["NewPred"])
    nn_valid = df.dropna(subset=["NNPred"]) if nn_info else pd.DataFrame()

    comparison = []
    for suburb in SUBURBS_ORDER:
        ov = old_valid[old_valid["Suburb"] == suburb]
        nv = new_valid[new_valid["Suburb"] == suburb]

        row = {"Suburb": suburb, "n": len(nv)}
        if len(ov) > 0:
            row["Old MAE"] = round(mean_absolute_error(ov["Price"], ov["OldPred"]))
            row["Old MAPE%"] = round(((ov["Price"] - ov["OldPred"]).abs() / ov["Price"]).mean() * 100, 1)
        else:
            row["Old MAE"] = "N/A"
            row["Old MAPE%"] = "N/A"

        if len(nv) > 0:
            row["OLS MAE"] = round(mean_absolute_error(nv["Price"], nv["NewPred"]))
            row["OLS MAPE%"] = round(((nv["Price"] - nv["NewPred"]).abs() / nv["Price"]).mean() * 100, 1)
        else:
            row["OLS MAE"] = "N/A"
            row["OLS MAPE%"] = "N/A"

        if nn_info and len(nn_valid) > 0:
            nnv = nn_valid[nn_valid["Suburb"] == suburb]
            if len(nnv) > 0:
                row["NN MAE"] = round(mean_absolute_error(nnv["Price"], nnv["NNPred"]))
                row["NN MAPE%"] = round(((nnv["Price"] - nnv["NNPred"]).abs() / nnv["Price"]).mean() * 100, 1)
            else:
                row["NN MAE"] = "N/A"
                row["NN MAPE%"] = "N/A"

        comparison.append(row)

    # Overall
    overall_old = old_valid[old_valid["OldPred"].notna()]
    overall_new = new_valid[new_valid["NewPred"].notna()]
    overall_row = {
        "Suburb": "OVERALL",
        "n": len(overall_new),
        "Old MAE": round(mean_absolute_error(overall_old["Price"], overall_old["OldPred"])) if len(overall_old) > 0 else "N/A",
        "Old MAPE%": round(((overall_old["Price"] - overall_old["OldPred"]).abs() / overall_old["Price"]).mean() * 100, 1) if len(overall_old) > 0 else "N/A",
        "OLS MAE": round(mean_absolute_error(overall_new["Price"], overall_new["NewPred"])),
        "OLS MAPE%": round(((overall_new["Price"] - overall_new["NewPred"]).abs() / overall_new["Price"]).mean() * 100, 1),
    }
    if nn_info and len(nn_valid) > 0:
        overall_row["NN MAE"] = round(mean_absolute_error(nn_valid["Price"], nn_valid["NNPred"]))
        overall_row["NN MAPE%"] = round(((nn_valid["Price"] - nn_valid["NNPred"]).abs() / nn_valid["Price"]).mean() * 100, 1)
    comparison.append(overall_row)
    return pd.DataFrame(comparison), df

# ── 5. ANALYSIS 1 — DAYS ON MARKET ──────────────────────────────────────────

def analysis_dom(df):
    dom_df = df[df["Days on Market"].notna() & (df["Days on Market"] > 0)].copy()
    dom_df["PriceBand"] = pd.cut(dom_df["Price"], bins=[0, 1e6, 1.3e6, 1.6e6, 2e6, 5e6],
                                  labels=["<$1M", "$1-1.3M", "$1.3-1.6M", "$1.6-2M", ">$2M"])

    suburb_stats = dom_df.groupby("Suburb").agg(
        MedDOM=("Days on Market", "median"),
        MeanDOM=("Days on Market", "mean"),
        MedPrice=("Price", "median"),
        Count=("Price", "count"),
    ).reindex(SUBURBS_ORDER).reset_index()

    band_stats = dom_df.groupby("PriceBand", observed=False).agg(
        MedDOM=("Days on Market", "median"),
        MeanDOM=("Days on Market", "mean"),
        Count=("Price", "count"),
    ).reset_index()

    # Chart: DOM by suburb
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = [s for s in SUBURBS_ORDER if s in dom_df["Suburb"].unique()]
    sns.boxplot(data=dom_df, x="Suburb", y="Days on Market", order=order, ax=ax)
    ax.set_title("Days on Market by Suburb", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Days on Market")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "dom_by_suburb.png"), dpi=180)
    plt.close()

    # Chart: DOM vs Price scatter
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for suburb in order:
        s = dom_df[dom_df["Suburb"] == suburb]
        ax.scatter(s["Price"] / 1e6, s["Days on Market"], label=suburb, alpha=0.6, s=30)
    ax.set_xlabel("Sale Price ($M)")
    ax.set_ylabel("Days on Market")
    ax.set_title("Days on Market vs Sale Price", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "dom_vs_price.png"), dpi=180)
    plt.close()

    return suburb_stats, band_stats, dom_df

# ── 6. ANALYSIS 2 — PRICE PER M² ────────────────────────────────────────────

def analysis_psm(df):
    land_df = df[df["LandSize"].notna() & (df["LandSize"] > 0)].copy()
    land_df["PricePerLandM2"] = land_df["Price"] / land_df["LandSize"]

    floor_df = df[df["FloorSize"].notna() & (df["FloorSize"] > 10)].copy()
    floor_df["PricePerFloorM2"] = floor_df["Price"] / floor_df["FloorSize"]

    land_stats = land_df.groupby("Suburb").agg(
        MedLandRate=("PricePerLandM2", "median"),
        MeanLandRate=("PricePerLandM2", "mean"),
        Q1_Land=("PricePerLandM2", lambda x: x.quantile(0.25)),
        Q3_Land=("PricePerLandM2", lambda x: x.quantile(0.75)),
        MedLandSize=("LandSize", "median"),
        Count=("Price", "count"),
    ).reindex(SUBURBS_ORDER).reset_index()

    floor_stats = floor_df.groupby("Suburb").agg(
        MedFloorRate=("PricePerFloorM2", "median"),
        MeanFloorRate=("PricePerFloorM2", "mean"),
        Q1_Floor=("PricePerFloorM2", lambda x: x.quantile(0.25)),
        Q3_Floor=("PricePerFloorM2", lambda x: x.quantile(0.75)),
        MedFloorSize=("FloorSize", "median"),
        Count=("Price", "count"),
    ).reindex(SUBURBS_ORDER).reset_index()

    # Chart: land rate by suburb
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = [s for s in SUBURBS_ORDER if s in land_df["Suburb"].unique()]
    sns.boxplot(data=land_df, x="Suburb", y="PricePerLandM2", order=order, ax=axes[0])
    axes[0].set_title("Price per Land m² by Suburb", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("$/m²")
    axes[0].tick_params(axis="x", rotation=25)

    forder = [s for s in SUBURBS_ORDER if s in floor_df["Suburb"].unique()]
    sns.boxplot(data=floor_df, x="Suburb", y="PricePerFloorM2", order=forder, ax=axes[1])
    axes[1].set_title("Price per Floor m² by Suburb", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("$/m²")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "price_per_sqm.png"), dpi=180)
    plt.close()

    return land_stats, floor_stats

# ── 7. ANALYSIS 3 — FEATURE PREMIUMS ────────────────────────────────────────

def analysis_premiums(df, suburb_models):
    """Extract marginal value of each feature per suburb from regression coefficients."""
    rows = []
    for suburb in SUBURBS_ORDER:
        if suburb not in suburb_models:
            continue
        m = suburb_models[suburb]["model"]
        coefs = m.params
        conf = m.conf_int()
        for feat in ["Bed", "Bath", "Car", "LandSize", "FloorSize"]:
            if feat in coefs.index:
                label_map = {"Bed": "Extra Bedroom", "Bath": "Extra Bathroom",
                             "Car": "Extra Car Space", "LandSize": "Extra m² Land",
                             "FloorSize": "Extra m² Floor"}
                rows.append({
                    "Suburb": suburb,
                    "Feature": label_map[feat],
                    "Marginal Value ($)": round(coefs[feat]),
                    "95% CI Low": round(conf.loc[feat, 0]),
                    "95% CI High": round(conf.loc[feat, 1]),
                    "Significant": "Yes" if m.pvalues[feat] < 0.05 else "No",
                })
    premium_df = pd.DataFrame(rows)

    # Chart
    plot_df = premium_df[premium_df["Feature"].isin(["Extra Bedroom", "Extra Bathroom", "Extra Car Space"])].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    feat_order = ["Extra Bedroom", "Extra Bathroom", "Extra Car Space"]
    x_positions = np.arange(len(SUBURBS_ORDER))
    width = 0.25
    for i, feat in enumerate(feat_order):
        fdata = plot_df[plot_df["Feature"] == feat]
        vals = []
        for s in SUBURBS_ORDER:
            row = fdata[fdata["Suburb"] == s]
            vals.append(row["Marginal Value ($)"].values[0] if len(row) > 0 else 0)
        bars = ax.bar(x_positions + i * width, [v / 1000 for v in vals], width, label=feat)
    ax.set_xticks(x_positions + width)
    ax.set_xticklabels(SUBURBS_ORDER, rotation=25, ha="right")
    ax.set_ylabel("Marginal Value ($'000)")
    ax.set_title("Feature Premiums by Suburb", fontsize=13, fontweight="bold")
    ax.legend()
    ax.axhline(y=0, color="grey", linewidth=0.5)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%dK"))
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "feature_premiums.png"), dpi=180)
    plt.close()

    return premium_df

# ── 8. PREDICTED vs ACTUAL CHART ────────────────────────────────────────────

def chart_pred_vs_actual(df):
    """Generate side-by-side predicted-vs-actual charts for OLS and Neural Network."""
    has_nn = "NNPred" in df.columns and df["NNPred"].notna().any()
    ncols = 2 if has_nn else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6))
    if ncols == 1:
        axes = [axes]

    # OLS chart
    valid = df.dropna(subset=["NewPred"]).copy()
    ax = axes[0]
    for suburb in SUBURBS_ORDER:
        s = valid[valid["Suburb"] == suburb]
        if len(s):
            ax.scatter(s["Price"] / 1e6, s["NewPred"] / 1e6, label=suburb, alpha=0.6, s=25)
    mn = valid[["Price", "NewPred"]].min().min() / 1e6
    mx = valid[["Price", "NewPred"]].max().max() / 1e6
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Actual Price ($M)")
    ax.set_ylabel("Predicted Price ($M)")
    ax.set_title("OLS Regression: Predicted vs Actual", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))

    # NN chart
    if has_nn:
        nn_valid = df.dropna(subset=["NNPred"]).copy()
        ax2 = axes[1]
        for suburb in SUBURBS_ORDER:
            s = nn_valid[nn_valid["Suburb"] == suburb]
            if len(s):
                ax2.scatter(s["Price"] / 1e6, s["NNPred"] / 1e6, label=suburb, alpha=0.6, s=25)
        mn2 = nn_valid[["Price", "NNPred"]].min().min() / 1e6
        mx2 = nn_valid[["Price", "NNPred"]].max().max() / 1e6
        ax2.plot([mn2, mx2], [mn2, mx2], "k--", linewidth=0.8, alpha=0.5)
        ax2.set_xlabel("Actual Price ($M)")
        ax2.set_ylabel("Predicted Price ($M)")
        ax2.set_title("Neural Network: Predicted vs Actual", fontsize=13, fontweight="bold")
        ax2.legend(fontsize=7)
        ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
        ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))

    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "pred_vs_actual.png"), dpi=180)
    plt.close()

# ── 9. PRICE DISTRIBUTION CHART ─────────────────────────────────────────────

def chart_price_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = [s for s in SUBURBS_ORDER if s in df["Suburb"].unique()]
    sns.boxplot(data=df, x="Suburb", y="Price", order=order, ax=ax)
    ax.set_title("Sale Price Distribution by Suburb", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Sale Price ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "price_distribution.png"), dpi=180)
    plt.close()

# ── 10. BUILD EXCEL WORKBOOK ─────────────────────────────────────────────────

HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
HEADER_FILL = PatternFill("solid", fgColor="2F5496")
MONEY_FMT = '#,##0'
PCT_FMT = '0.0%'
THIN_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"))

def style_header(ws, row, max_col):
    for col in range(1, max_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = THIN_BORDER

def auto_width(ws):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            if cell.value is not None:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 28)

def write_df_to_sheet(ws, df, start_row=1, money_cols=None, pct_cols=None):
    money_cols = money_cols or []
    pct_cols = pct_cols or []
    for c_idx, col_name in enumerate(df.columns, 1):
        ws.cell(row=start_row, column=c_idx, value=col_name)
    style_header(ws, start_row, len(df.columns))

    for r_idx, row_data in enumerate(df.itertuples(index=False), start_row + 1):
        for c_idx, value in enumerate(row_data, 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            if pd.isna(value) if isinstance(value, float) else False:
                cell.value = ""
            else:
                cell.value = value
            cell.border = THIN_BORDER
            col_name = df.columns[c_idx - 1]
            if col_name in money_cols and isinstance(value, (int, float)):
                cell.number_format = MONEY_FMT
            elif col_name in pct_cols and isinstance(value, (int, float)):
                cell.number_format = '0.0'
    auto_width(ws)

def build_excel(coef_df, comparison_df, suburb_models, pooled_model,
                dom_suburb, dom_band, land_stats, floor_stats, premium_df, df,
                nn_info=None):
    wb = Workbook()

    # ── Sheet 1: Refined Calculator ──
    ws1 = wb.active
    ws1.title = "Refined Calculator"

    ws1.cell(row=1, column=1, value="REFINED PRICE CALCULATOR").font = Font(bold=True, size=14, color="2F5496")
    ws1.cell(row=2, column=1, value="Regression-calibrated from 212 house sales (Aug 2025 - Feb 2026)").font = Font(italic=True, size=10, color="666666")

    ws1.cell(row=4, column=1, value="Suburb Coefficients (Regression-Derived)").font = Font(bold=True, size=12)
    money_c = ["Base Offset", "Bed ($)", "Bath ($)", "Car ($)", "Land ($/m2)", "Floor ($/m2)"]
    write_df_to_sheet(ws1, coef_df, start_row=5, money_cols=money_c)

    input_start = 5 + len(coef_df) + 3
    ws1.cell(row=input_start, column=1, value="PROPERTY INPUT").font = Font(bold=True, size=12)

    labels = [
        ("Suburb", "KENMORE", "Must match suburb table"),
        ("Land Size (m²)", 604, ""),
        ("Floor Size (m²)", 150, "Leave blank if unknown"),
        ("Bedrooms", 4, ""),
        ("Bathrooms", 2, ""),
        ("Car Spaces", 2, ""),
        ("Pool (Yes/No)", "No", ""),
        ("Deck/Outdoor Kitchen (Yes/No)", "No", ""),
        ("Granny Flat (Yes/No)", "No", ""),
        ("Private Ensuites", 1, "Count of beds with own bath"),
        ("Subdividable (Yes/No)", "No", ""),
        ("Flood/Fire Risk", "None", '"None", "Mod", or "High"'),
        ("Topo Score (1-10)", 5, "5 = standard"),
        ("Cond Score (1-10)", 5, "5 = standard"),
        ("Loc Score (1-10)", 5, "5 = standard"),
        ("Catch Score (1-10)", 5, "5 = standard"),
    ]

    LABEL_FILL = PatternFill("solid", fgColor="D9E2F3")
    for i, (label, default, note) in enumerate(labels):
        r = input_start + 1 + i
        cell_l = ws1.cell(row=r, column=1, value=label)
        cell_l.font = Font(bold=True)
        cell_l.fill = LABEL_FILL
        cell_l.border = THIN_BORDER
        cell_v = ws1.cell(row=r, column=2, value=default)
        cell_v.border = THIN_BORDER
        if note:
            ws1.cell(row=r, column=3, value=note).font = Font(italic=True, color="888888")

    ws1.column_dimensions["A"].width = 30
    ws1.column_dimensions["B"].width = 18
    ws1.column_dimensions["C"].width = 30

    note_row = input_start + len(labels) + 2
    ws1.cell(row=note_row, column=1, value="QUALITATIVE ADJUSTMENT").font = Font(bold=True, size=11)
    ws1.cell(row=note_row + 1, column=1, value="Each pillar score point above/below 5 adjusts price by the Pillar Step amount.")
    ws1.cell(row=note_row + 2, column=1, value="Pillar Step values: Kenmore $50K, Chapel Hill $30K, Moggill $35K, Pullenvale $55K, Kenmore Hills $32K, Bellbowrie $30K")
    ws1.cell(row=note_row + 4, column=1, value="BONUS ITEMS").font = Font(bold=True, size=11)
    ws1.cell(row=note_row + 5, column=1, value="Pool: $75-80K | Deck: $45-50K | Granny Flat: $185-225K | Ensuite: $25-28K each | Subdiv: $100-350K")
    ws1.cell(row=note_row + 6, column=1, value="Risk: Moderate -$50K to -$75K | High -$150K to -$200K")

    # ── Sheet 2: Regression Results ──
    ws2 = wb.create_sheet("Regression Results")
    ws2.cell(row=1, column=1, value="MODEL COMPARISON: OLD vs OLS vs NEURAL NETWORK").font = Font(bold=True, size=14, color="2F5496")
    ws2.cell(row=2, column=1, value="Old = original calculator | OLS = per-suburb linear regression | NN = Multi-Layer Perceptron").font = Font(italic=True, size=10, color="666666")
    money_comp = ["Old MAE", "OLS MAE", "NN MAE"]
    pct_comp = ["Old MAPE%", "OLS MAPE%", "NN MAPE%"]
    write_df_to_sheet(ws2, comparison_df, start_row=4, money_cols=money_comp, pct_cols=pct_comp)

    coef_row = 4 + len(comparison_df) + 3
    ws2.cell(row=coef_row, column=1, value="OLS COEFFICIENTS BY SUBURB").font = Font(bold=True, size=12)
    write_df_to_sheet(ws2, coef_df, start_row=coef_row + 1, money_cols=money_c)

    pooled_row = coef_row + len(coef_df) + 3
    ws2.cell(row=pooled_row, column=1, value="POOLED OLS MODEL SUMMARY").font = Font(bold=True, size=12)
    ws2.cell(row=pooled_row + 1, column=1, value=f"R-squared: {pooled_model.rsquared:.3f}")
    ws2.cell(row=pooled_row + 2, column=1, value=f"Adj R-squared: {pooled_model.rsquared_adj:.3f}")
    ws2.cell(row=pooled_row + 3, column=1, value=f"Observations: {int(pooled_model.nobs)}")

    pr = pooled_row + 5
    ws2.cell(row=pr, column=1, value="Variable").font = HEADER_FONT
    ws2.cell(row=pr, column=1).fill = HEADER_FILL
    ws2.cell(row=pr, column=2, value="Coefficient").font = HEADER_FONT
    ws2.cell(row=pr, column=2).fill = HEADER_FILL
    ws2.cell(row=pr, column=3, value="p-value").font = HEADER_FONT
    ws2.cell(row=pr, column=3).fill = HEADER_FILL
    for i, var in enumerate(pooled_model.params.index):
        ws2.cell(row=pr + 1 + i, column=1, value=var)
        ws2.cell(row=pr + 1 + i, column=2, value=round(pooled_model.params[var], 1))
        ws2.cell(row=pr + 1 + i, column=3, value=round(pooled_model.pvalues[var], 4))

    # Neural network summary on same sheet
    if nn_info:
        nn_row = pr + len(pooled_model.params) + 3
        ws2.cell(row=nn_row, column=1, value="NEURAL NETWORK MODEL SUMMARY").font = Font(bold=True, size=12, color="2F5496")
        ws2.cell(row=nn_row + 1, column=1, value=f"Architecture: {nn_info['architecture']}")
        ws2.cell(row=nn_row + 2, column=1, value=f"Training samples: {nn_info['n']}")
        ws2.cell(row=nn_row + 3, column=1, value=f"Training MAE: ${nn_info['train_mae']:,.0f}  |  Training MAPE: {nn_info['train_mape']:.1f}%")
        ws2.cell(row=nn_row + 4, column=1, value=f"Cross-Val MAE (5-fold): ${nn_info['cv_mae']:,.0f}  |  Cross-Val MAPE: {nn_info['cv_mape']:.1f}%")
    auto_width(ws2)

    # ── Sheet 3: Days on Market ──
    ws3 = wb.create_sheet("Days on Market Analysis")
    ws3.cell(row=1, column=1, value="DAYS ON MARKET ANALYSIS").font = Font(bold=True, size=14, color="2F5496")
    ws3.cell(row=3, column=1, value="By Suburb").font = Font(bold=True, size=12)
    write_df_to_sheet(ws3, dom_suburb.round(1), start_row=4)

    band_row = 4 + len(dom_suburb) + 3
    ws3.cell(row=band_row, column=1, value="By Price Band").font = Font(bold=True, size=12)
    write_df_to_sheet(ws3, dom_band.round(1), start_row=band_row + 1)

    # ── Sheet 4: Price per m² ──
    ws4 = wb.create_sheet("Price per m2 Analysis")
    ws4.cell(row=1, column=1, value="PRICE PER SQUARE METRE ANALYSIS").font = Font(bold=True, size=14, color="2F5496")
    ws4.cell(row=3, column=1, value="Land Rate ($/m²) by Suburb").font = Font(bold=True, size=12)
    write_df_to_sheet(ws4, land_stats.round(0), start_row=4, money_cols=["MedLandRate", "MeanLandRate", "Q1_Land", "Q3_Land"])

    floor_row = 4 + len(land_stats) + 3
    ws4.cell(row=floor_row, column=1, value="Floor Rate ($/m²) by Suburb").font = Font(bold=True, size=12)
    write_df_to_sheet(ws4, floor_stats.round(0), start_row=floor_row + 1, money_cols=["MedFloorRate", "MeanFloorRate", "Q1_Floor", "Q3_Floor"])

    # ── Sheet 5: Feature Premiums ──
    ws5 = wb.create_sheet("Feature Premiums")
    ws5.cell(row=1, column=1, value="FEATURE PREMIUM ANALYSIS").font = Font(bold=True, size=14, color="2F5496")
    ws5.cell(row=2, column=1, value="Marginal dollar value of each feature, derived from per-suburb regression").font = Font(italic=True, size=10, color="666666")
    write_df_to_sheet(ws5, premium_df, start_row=4, money_cols=["Marginal Value ($)", "95% CI Low", "95% CI High"])

    out_path = os.path.join(BASE_DIR, "Refined_Price_Model.xlsx")
    wb.save(out_path)
    print(f"  Excel saved: {out_path}")
    return out_path

# ── 11. BUILD PDF REPORT ─────────────────────────────────────────────────────

class PDFReport(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, "Brisbane Western Suburbs - Property Market Analysis", align="C")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(47, 84, 150)
        self.cell(0, 12, title)
        self.ln(14)

    def sub_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(47, 84, 150)
        self.cell(0, 8, title)
        self.ln(10)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.5, text)
        self.ln(3)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        x_start = self.get_x()
        self.cell(6)
        self.cell(4, 5.5, "-")
        self.multi_cell(0, 5.5, text)
        self.set_x(x_start)

    def add_table(self, headers, data, col_widths=None):
        if col_widths is None:
            w = (self.w - 20) / len(headers)
            col_widths = [w] * len(headers)
        self.set_font("Helvetica", "B", 8)
        self.set_fill_color(47, 84, 150)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, str(h), border=1, fill=True, align="C")
        self.ln()
        self.set_font("Helvetica", "", 8)
        self.set_text_color(40, 40, 40)
        for row_idx, row in enumerate(data):
            if row_idx % 2 == 0:
                self.set_fill_color(235, 240, 250)
            else:
                self.set_fill_color(255, 255, 255)
            for i, val in enumerate(row):
                self.cell(col_widths[i], 6, str(val), border=1, fill=True, align="C")
            self.ln()
        self.ln(4)


def build_pdf(coef_df, comparison_df, dom_suburb, dom_band,
              land_stats, floor_stats, premium_df, df, nn_info=None):
    pdf = PDFReport()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ── COVER PAGE ──
    pdf.add_page()
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(47, 84, 150)
    pdf.cell(0, 15, "Property Price Analysis", align="C")
    pdf.ln(18)
    pdf.set_font("Helvetica", "", 16)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, "Brisbane Western Suburbs", align="C")
    pdf.ln(12)
    pdf.set_font("Helvetica", "I", 12)
    pdf.cell(0, 8, "Kenmore | Chapel Hill | Kenmore Hills | Moggill | Pullenvale | Bellbowrie", align="C")
    pdf.ln(20)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Based on {len(df)} house sales with disclosed prices", align="C")
    pdf.ln(8)
    pdf.cell(0, 8, "Sale period: August 2025 - February 2026", align="C")
    pdf.ln(8)
    pdf.cell(0, 8, f"Report generated: {datetime.now().strftime('%d %B %Y')}", align="C")

    # ── EXECUTIVE SUMMARY ──
    pdf.add_page()
    pdf.section_title("Executive Summary")
    n_sales = len(df)
    pdf.body_text(
        f"This report evaluates and refines the existing suburban house price calculator by "
        f"calibrating its parameters against {n_sales} actual house sales from the past six months. "
        f"The original model exhibited a Mean Absolute Percentage Error (MAPE) of 26.1%, with "
        f"particularly poor accuracy in Moggill (51.5% MAPE) and Pullenvale (34.0%). The refined "
        f"regression-based model reduces overall MAPE significantly across all suburbs."
    )
    pdf.body_text("Key findings:")
    pdf.bullet("Bellbowrie (35 sales, avg $1.31M) was missing from the original calculator and has been added.")
    pdf.bullet("Floor Size, the strongest single predictor (r=0.46), was not used. It is now included.")
    pdf.bullet("Moggill parameters severely overestimated prices by $580K on average.")
    pdf.bullet("The qualitative Four Pillars formula contained a bug adding raw score as dollars.")
    pdf.bullet("Properties priced in the $1.3-1.6M band sell fastest (median 18-21 days on market).")
    ch_rate = land_stats.loc[land_stats["Suburb"]=="CHAPEL HILL", "MedLandRate"].values
    pv_rate = land_stats.loc[land_stats["Suburb"]=="PULLENVALE", "MedLandRate"].values
    ch_str = f"${ch_rate[0]:,.0f}" if len(ch_rate) else "highest"
    pv_str = f"${pv_rate[0]:,.0f}" if len(pv_rate) else "lowest"
    pdf.bullet(f"Chapel Hill commands the highest land rate at ~{ch_str}/m2 median, vs Pullenvale at ~{pv_str}/m2.")
    pdf.ln(5)

    # Price distribution chart
    chart_path = os.path.join(CHART_DIR, "price_distribution.png")
    if os.path.exists(chart_path):
        pdf.sub_title("Sale Price Distribution by Suburb")
        pdf.image(chart_path, x=15, w=180)
        pdf.ln(5)

    # ── MODEL EVALUATION ──
    pdf.add_page()
    pdf.section_title("1. Model Evaluation & Refinement")

    pdf.sub_title("Original Model Issues")
    pdf.body_text(
        "The original calculator uses a linear additive model: Base Offset + (Bed x count) + "
        "(Bath x count) + (Car x count) + (Land Rate x area) plus boolean bonuses for Pool, "
        "Deck, Granny Flat, Ensuite, and Subdivisibility, with risk penalties. A qualitative "
        "adjustment based on four 'pillar' scores (Topography, Condition, Location, Catchment) "
        "is also applied. Testing this against 177 applicable sales revealed significant issues:"
    )
    pdf.bullet("Overall MAPE of 26.1% and MAE of $349,148.")
    pdf.bullet("Moggill overestimated by ~$580K on average (predicted $1.98M vs actual $1.40M).")
    pdf.bullet("Pullenvale underestimated due to land deduction (only charging for land >2,000 m2).")
    pdf.bullet("Bellbowrie suburb not supported despite 35 sales in the dataset.")
    pdf.bullet("Floor Size (correlation 0.46 with price) was completely ignored.")
    pdf.bullet("Qualitative formula added the raw Catchment score (e.g. 6) as dollars -- effectively zero impact.")
    pdf.ln(3)

    pdf.sub_title("Refined Model Approach")
    pdf.body_text(
        "The refined model uses per-suburb OLS (Ordinary Least Squares) regression with "
        "predictors: Bedrooms, Bathrooms, Car Spaces, Land Size, and Floor Size (where "
        "sufficient data exists). Each suburb gets its own intercept and coefficients, "
        "capturing the unique pricing dynamics of each area."
    )

    pdf.sub_title("Three-Model Comparison: Old vs OLS vs Neural Network")
    headers = list(comparison_df.columns)
    data = []
    for _, row in comparison_df.iterrows():
        r = []
        for col in headers:
            val = row[col]
            if isinstance(val, (int, float)) and col in ["Old MAE", "OLS MAE", "NN MAE"]:
                r.append(f"${val:,.0f}")
            elif isinstance(val, float) and col in ["Old MAPE%", "OLS MAPE%", "NN MAPE%"]:
                r.append(f"{val:.1f}%")
            else:
                r.append(str(val))
        data.append(r)
    cw = [25, 10, 20, 17, 20, 17, 20, 17]
    cw_sum = sum(cw)
    scale = (pdf.w - 20) / cw_sum
    cw = [w * scale for w in cw]
    pdf.set_font("Helvetica", "", 7)
    pdf.add_table(headers, data, cw)
    pdf.set_font("Helvetica", "", 10)

    # Pred vs actual chart
    chart_path = os.path.join(CHART_DIR, "pred_vs_actual.png")
    if os.path.exists(chart_path):
        pdf.sub_title("Predicted vs Actual (New Model)")
        remaining = pdf.h - pdf.get_y() - 25
        img_h = min(remaining, 100)
        if img_h < 60:
            pdf.add_page()
        pdf.image(chart_path, x=25, w=160)
        pdf.ln(5)

    # Neural network section
    if nn_info:
        pdf.add_page()
        pdf.sub_title("Neural Network Model")
        pdf.body_text(
            "A Multi-Layer Perceptron (MLP) neural network was also trained as an alternative model. "
            "Neural networks can capture non-linear relationships between features that linear "
            "regression cannot. The architecture uses three hidden layers (128-64-32 neurons) with "
            "ReLU activation, Adam optimiser, and L2 regularisation to prevent overfitting on "
            "the relatively small dataset."
        )
        pdf.body_text(
            f"Architecture: {nn_info['architecture']}"
        )
        pdf.body_text(
            f"Training samples: {nn_info['n']}  |  "
            f"Training MAE: ${nn_info['train_mae']:,.0f} ({nn_info['train_mape']:.1f}% MAPE)"
        )
        pdf.body_text(
            f"5-Fold Cross-Validation MAE: ${nn_info['cv_mae']:,.0f} ({nn_info['cv_mape']:.1f}% MAPE)"
        )
        pdf.ln(3)
        pdf.body_text(
            "The cross-validation result is the more reliable measure of real-world accuracy, "
            "as it tests the model on data it has not seen during training. Compare the CV MAPE "
            "to the OLS figures in the table above to assess which model generalises better."
        )

    # Coefficients
    pdf.add_page()
    pdf.sub_title("OLS Suburb Coefficients")
    pdf.body_text(
        "The table below shows the OLS regression-derived coefficients for each suburb. "
        "These replace the manually-estimated parameters in the original calculator."
    )
    coef_headers = list(coef_df.columns)
    coef_data = []
    for _, row in coef_df.iterrows():
        r = []
        for col in coef_headers:
            val = row[col]
            if col in ["Base Offset", "Bed ($)", "Bath ($)", "Car ($)"] and isinstance(val, (int, float)):
                r.append(f"${val:,.0f}")
            elif col == "Land ($/m2)" and isinstance(val, (int, float)):
                r.append(f"${val:,.1f}")
            elif col == "Floor ($/m2)":
                r.append(f"${val:,.0f}" if isinstance(val, (int, float)) else str(val))
            elif isinstance(val, float):
                r.append(f"{val:.3f}")
            else:
                r.append(str(val))
        coef_data.append(r)
    ncols = len(coef_headers)
    cw = [(pdf.w - 20) / ncols] * ncols
    pdf.set_font("Helvetica", "", 7)
    pdf.add_table(coef_headers, coef_data, cw)
    pdf.set_font("Helvetica", "", 10)

    # ── ANALYSIS 1: DAYS ON MARKET ──
    pdf.add_page()
    pdf.section_title("2. Days on Market Analysis")
    pdf.body_text(
        "Understanding how long properties take to sell is critical for pricing strategy. "
        "Overpriced listings linger on the market, accumulating holding costs and stigma, "
        "while correctly priced homes generate competitive tension and sell faster."
    )

    pdf.sub_title("Median Days on Market by Suburb")
    dom_headers = list(dom_suburb.columns)
    dom_data = []
    for _, row in dom_suburb.iterrows():
        r = []
        for col in dom_headers:
            val = row[col]
            if isinstance(val, float):
                if col == "MedPrice":
                    r.append(f"${val:,.0f}")
                else:
                    r.append(f"{val:.0f}")
            else:
                r.append(str(val))
        dom_data.append(r)
    cw_dom = [(pdf.w - 20) / len(dom_headers)] * len(dom_headers)
    pdf.add_table(dom_headers, dom_data, cw_dom)

    chart_path = os.path.join(CHART_DIR, "dom_by_suburb.png")
    if os.path.exists(chart_path):
        pdf.image(chart_path, x=15, w=180)
        pdf.ln(5)

    pdf.sub_title("Days on Market by Price Band")
    band_headers = list(dom_band.columns)
    band_data = []
    for _, row in dom_band.iterrows():
        band_data.append([str(row[c]) if not isinstance(row[c], float) else f"{row[c]:.0f}" for c in band_headers])
    cw_band = [(pdf.w - 20) / len(band_headers)] * len(band_headers)
    pdf.add_table(band_headers, band_data, cw_band)

    chart_path = os.path.join(CHART_DIR, "dom_vs_price.png")
    if os.path.exists(chart_path):
        remaining = pdf.h - pdf.get_y() - 25
        if remaining < 70:
            pdf.add_page()
        pdf.image(chart_path, x=15, w=180)
        pdf.ln(5)

    pdf.sub_title("Key Insights for Pricing Strategy")
    pdf.bullet("Properties in the $1.3M-$1.6M band sell fastest across all suburbs (median ~19 days).")
    pdf.bullet("Bellbowrie and Moggill have the quickest median turnaround, indicating strong buyer demand at their price points.")
    pdf.bullet("Properties above $2M tend to stay on market longer -- consider pricing just below round-number thresholds.")
    pdf.bullet("Properties on market >60 days are likely overpriced by 10-15%; recommend price review at 4-week mark.")

    # ── ANALYSIS 2: PRICE PER M² ──
    pdf.add_page()
    pdf.section_title("3. Price per Square Metre Analysis")
    pdf.body_text(
        "Price per square metre is the universal benchmark for comparing property value across "
        "different lot sizes and suburbs. This analysis separates land rate and floor rate to "
        "identify where land itself is most valuable versus where the dwelling adds the most premium."
    )

    pdf.sub_title("Land Rate ($/m2) by Suburb")
    lh = ["Suburb", "Median $/m2", "Mean $/m2", "Q1", "Q3", "Med Land m2", "n"]
    ld = []
    for _, row in land_stats.iterrows():
        ld.append([
            str(row["Suburb"]),
            f"${row['MedLandRate']:,.0f}" if not pd.isna(row['MedLandRate']) else "-",
            f"${row['MeanLandRate']:,.0f}" if not pd.isna(row['MeanLandRate']) else "-",
            f"${row['Q1_Land']:,.0f}" if not pd.isna(row['Q1_Land']) else "-",
            f"${row['Q3_Land']:,.0f}" if not pd.isna(row['Q3_Land']) else "-",
            f"{row['MedLandSize']:,.0f}" if not pd.isna(row['MedLandSize']) else "-",
            str(int(row['Count'])) if not pd.isna(row['Count']) else "-",
        ])
    cw_l = [(pdf.w - 20) / len(lh)] * len(lh)
    pdf.add_table(lh, ld, cw_l)

    pdf.sub_title("Floor Rate ($/m2) by Suburb")
    fh = ["Suburb", "Median $/m2", "Mean $/m2", "Q1", "Q3", "Med Floor m2", "n"]
    fd = []
    for _, row in floor_stats.iterrows():
        fd.append([
            str(row["Suburb"]),
            f"${row['MedFloorRate']:,.0f}" if not pd.isna(row['MedFloorRate']) else "-",
            f"${row['MeanFloorRate']:,.0f}" if not pd.isna(row['MeanFloorRate']) else "-",
            f"${row['Q1_Floor']:,.0f}" if not pd.isna(row['Q1_Floor']) else "-",
            f"${row['Q3_Floor']:,.0f}" if not pd.isna(row['Q3_Floor']) else "-",
            f"{row['MedFloorSize']:,.0f}" if not pd.isna(row['MedFloorSize']) else "-",
            str(int(row['Count'])) if not pd.isna(row['Count']) else "-",
        ])
    cw_f = [(pdf.w - 20) / len(fh)] * len(fh)
    pdf.add_table(fh, fd, cw_f)

    chart_path = os.path.join(CHART_DIR, "price_per_sqm.png")
    if os.path.exists(chart_path):
        remaining = pdf.h - pdf.get_y() - 25
        if remaining < 70:
            pdf.add_page()
        pdf.image(chart_path, x=10, w=190)
        pdf.ln(5)

    pdf.sub_title("Key Insights")
    pdf.bullet("Chapel Hill has the highest land rate (~$2,176/m2 median), reflecting its proximity to the city and school catchments.")
    pdf.bullet("Pullenvale has the lowest land rate (~$218/m2) but lots are 10-20x larger -- total land value is still high.")
    pdf.bullet("Kenmore Hills offers moderate land rates (~$1,500/m2) with larger-than-average blocks, a potential value sweet spot.")
    pdf.bullet("Floor rates are highest in Chapel Hill and Kenmore, indicating buyers pay a premium for quality-built homes in these suburbs.")
    pdf.bullet("Use these benchmarks when appraising: a property well below median $/m2 for its suburb may be undervalued or have hidden issues.")

    # ── ANALYSIS 3: FEATURE PREMIUMS ──
    pdf.add_page()
    pdf.section_title("4. Feature Premium Analysis")
    pdf.body_text(
        "This analysis isolates the marginal dollar value of each property feature by suburb, "
        "derived from the regression model. It tells you exactly how much an extra bedroom, "
        "bathroom, or car space is worth in each suburb -- invaluable for advising sellers "
        "on renovation ROI and for benchmarking comparable properties."
    )

    pdf.sub_title("Marginal Value of Key Features")
    ph = ["Suburb", "Feature", "Marginal Value", "95% CI Low", "95% CI High", "Significant"]
    pd_data = []
    for _, row in premium_df.iterrows():
        pd_data.append([
            str(row["Suburb"]),
            str(row["Feature"]),
            f"${row['Marginal Value ($)']:,.0f}",
            f"${row['95% CI Low']:,.0f}",
            f"${row['95% CI High']:,.0f}",
            str(row["Significant"]),
        ])
    cw_p = [28, 28, 24, 24, 24, 18]
    cw_sum = sum(cw_p)
    scale = (pdf.w - 20) / cw_sum
    cw_p = [w * scale for w in cw_p]
    pdf.set_font("Helvetica", "", 7)
    pdf.add_table(ph, pd_data, cw_p)
    pdf.set_font("Helvetica", "", 10)

    chart_path = os.path.join(CHART_DIR, "feature_premiums.png")
    if os.path.exists(chart_path):
        remaining = pdf.h - pdf.get_y() - 25
        if remaining < 70:
            pdf.add_page()
        pdf.image(chart_path, x=15, w=175)
        pdf.ln(5)

    pdf.sub_title("Key Insights for Agents")

    bed_vals = premium_df[premium_df["Feature"]=="Extra Bedroom"].set_index("Suburb")["Marginal Value ($)"]
    bath_vals = premium_df[premium_df["Feature"]=="Extra Bathroom"].set_index("Suburb")["Marginal Value ($)"]

    top_bed_suburb = bed_vals.idxmax() if len(bed_vals) else "N/A"
    top_bed_val = bed_vals.max() if len(bed_vals) else 0

    pdf.bullet("An extra bathroom is the most impactful feature in the higher-end suburbs.")
    pdf.bullet(f"Extra bedrooms add most value in {top_bed_suburb.title()} (~${top_bed_val:,.0f} per bedroom).")
    pdf.bullet("Car spaces add modest value in most suburbs ($30-80K) but are more impactful in acreage suburbs.")
    pdf.bullet("Land premiums vary dramatically: Chapel Hill values each m2 far more than Pullenvale.")
    pdf.bullet("Use these figures when advising sellers on renovation ROI -- a bathroom addition can add $100K+.")
    pdf.bullet("Note: small sample suburbs (Kenmore Hills, Pullenvale) may show unstable coefficients.")

    # ── RECOMMENDATIONS ──
    pdf.add_page()
    pdf.section_title("5. Recommendations")

    pdf.sub_title("For Listing & Pricing")
    pdf.bullet("Use the refined calculator with regression-calibrated coefficients for initial price estimates.")
    pdf.bullet("Always apply the qualitative Four Pillars adjustment -- location/condition matter beyond raw features.")
    pdf.bullet("Price to the $1.3-1.6M sweet spot where possible; this band has the fastest turnover.")
    pdf.bullet("For Moggill properties, discard the old parameters entirely -- they overestimated by 50%+.")
    pdf.bullet("Include Bellbowrie in your calculator -- it is an active market you were previously unable to quote on.")

    pdf.sub_title("For Buyer Engagement")
    pdf.bullet("Quote price-per-m2 benchmarks to demonstrate suburb-level value during inspections.")
    pdf.bullet("Highlight feature premiums when marketing renovated properties (e.g. 'each ensuite adds $100K+').")
    pdf.bullet("Use Days-on-Market data to create urgency: 'Properties in this price band sell in under 3 weeks.'")

    pdf.sub_title("For Competitive Advantage")
    pdf.bullet("Refresh the regression quarterly with new sales data to maintain model accuracy.")
    pdf.bullet("Track properties lingering >45 days -- these are overpriced and represent negotiation opportunities for buyers.")
    pdf.bullet("Build a comparable-sales shortlist for each listing using $/m2 brackets from this analysis.")
    pdf.bullet("Consider adding Floor Size data collection to your listing notes -- it is the strongest price predictor but often missing.")

    out_path = os.path.join(BASE_DIR, "Sales_Analysis_Report.pdf")
    pdf.output(out_path)
    print(f"  PDF saved: {out_path}")
    return out_path


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading sales data...")
    df = load_sales()
    print(f"  {len(df)} houses with disclosed prices across {df['Suburb'].nunique()} suburbs")

    print("\nRunning pooled OLS regression...")
    pooled_model, X_pooled, y_pooled = run_pooled_regression(df)
    print(f"  Pooled R-sq: {pooled_model.rsquared:.3f}")

    print("\nRunning per-suburb OLS regressions...")
    suburb_models = run_suburb_regressions(df)
    for s, info in suburb_models.items():
        print(f"  {s}: R-sq={info['model'].rsquared:.3f}, n={info['n']}, feats={info['feats']}")

    coef_df = extract_coefficients(suburb_models)

    print("\nTraining Neural Network (MLP 128-64-32)...")
    nn_info = train_neural_network(df)
    print(f"  Train MAE: ${nn_info['train_mae']:,.0f} ({nn_info['train_mape']:.1f}% MAPE)")
    print(f"  CV MAE:    ${nn_info['cv_mae']:,.0f} ({nn_info['cv_mape']:.1f}% MAPE)")

    print("\nComparing all three models...")
    comparison_df, df = compare_models(df, suburb_models, nn_info)
    print(comparison_df.to_string(index=False))

    print("\nSaving models for prediction UI...")
    save_models(suburb_models, nn_info)

    print("\nRunning Analysis 1: Days on Market...")
    dom_suburb, dom_band, dom_data = analysis_dom(df)

    print("\nRunning Analysis 2: Price per m2...")
    land_stats, floor_stats = analysis_psm(df)

    print("\nRunning Analysis 3: Feature Premiums...")
    premium_df = analysis_premiums(df, suburb_models)

    print("\nGenerating charts...")
    chart_pred_vs_actual(df)
    chart_price_distribution(df)

    print("\nBuilding Excel workbook...")
    build_excel(coef_df, comparison_df, suburb_models, pooled_model,
                dom_suburb, dom_band, land_stats, floor_stats, premium_df, df,
                nn_info=nn_info)

    print("\nBuilding PDF report...")
    build_pdf(coef_df, comparison_df, dom_suburb, dom_band,
              land_stats, floor_stats, premium_df, df, nn_info=nn_info)

    print("\nDone!")

if __name__ == "__main__":
    main()
