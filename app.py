"""
=============================================================================
Sagemcom Tunisie - PFE : Maintenance Predictive Four CMS
=============================================================================
Application : app.py  (Streamlit)
Auteur      : Ferjani Moemen
Encadrant   : JAZI Abdelhamid - Business Intelligence Engineer
Date        : Avril 2026

Lancement :
    streamlit run app.py

Architecture :
    - L'utilisateur saisit uniquement metric1 a metric9 (valeurs brutes)
    - L'app calcule automatiquement les 18 features necessaires (rolling stats,
      age machine, features temporelles) depuis l'historique stocke localement
    - Onglet Retrain : upload d'un nouveau CSV -> pipeline complet -> selection
      automatique du meilleur modele -> export ONNX -> log MLflow
    - Compatible avec tout nouveau dataset au meme format que le CSV original

Dependances :
    pip install streamlit plotly pandas numpy onnxruntime onnxmltools
                xgboost lightgbm scikit-learn imbalanced-learn shap mlflow
=============================================================================
"""

import sys
import os
import json
import warnings
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import onnxruntime as rt
import mlflow
import mlflow.xgboost
import mlflow.lightgbm
import xgboost as xgb
import lightgbm as lgb
import shap

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics         import (
    roc_auc_score, recall_score, precision_score,
    f1_score, average_precision_score, confusion_matrix
)
from imblearn.over_sampling  import SMOTE
from onnxmltools.convert     import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

# =============================================================================
# CONSTANTS
# =============================================================================

ML_DIR         = "ml_outputs"
HISTORY_FILE   = os.path.join(ML_DIR, "device_history.json")
ONNX_PATH      = os.path.join(ML_DIR, "model.onnx")
MAPPING_PATH   = os.path.join(ML_DIR, "feature_mapping.json")
METRICS_PATH   = os.path.join(ML_DIR, "final_metrics.json")
SHAP_PATH      = os.path.join(ML_DIR, "shap_importance.csv")
COMP_PATH      = os.path.join(ML_DIR, "model_comparison.csv")
MLFLOW_URI     = os.path.join(ML_DIR, "mlruns")

SIGNAL_METRICS = ["metric2", "metric4", "metric7"]
DROP_METRICS   = ["metric3", "metric6", "metric8"]
ALL_RAW        = ["metric1","metric2","metric3","metric4",
                  "metric5","metric6","metric7","metric8","metric9"]

FEATURE_NAMES  = [
    "metric1","metric2","metric4","metric5","metric7","metric9",
    "metric2_roll3_mean","metric2_roll7_mean","metric2_roll7_max",
    "metric4_roll3_mean","metric4_roll7_mean","metric4_roll7_max",
    "metric7_roll3_mean","metric7_roll7_mean","metric7_roll7_max",
    "device_age_days","month","dayofweek"
]

THRESHOLD = 0.10
os.makedirs(ML_DIR, exist_ok=True)

# =============================================================================
# PAGE CONFIG & CSS
# =============================================================================

st.set_page_config(
    page_title="Maintenance Predictive - Sagemcom",
    page_icon="U+1F527",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #002B5C 0%, #1F3864 100%);
        padding: 1.4rem 2rem; border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.7rem; }
    .main-header p  { color: #B8C9E1; margin: 0.3rem 0 0; font-size: 0.9rem; }
    .risk-low      { background:#d4edda; border-left:5px solid #28a745;
                     padding:1rem; border-radius:8px; }
    .risk-moderate { background:#fff3cd; border-left:5px solid #ffc107;
                     padding:1rem; border-radius:8px; }
    .risk-high     { background:#f8d7da; border-left:5px solid #dc3545;
                     padding:1rem; border-radius:8px; }
    .risk-critical { background:#721c24; border-left:5px solid #491217;
                     padding:1rem; border-radius:8px; color:white; }
    .info-box { background:#196aa7; border-left:4px solid #3498db;
                padding:0.8rem; border-radius:6px; margin:0.5rem 0; }
    .footer { text-align:center; color:#6c757d; font-size:0.8rem;
              margin-top:2rem; padding-top:1rem;
              border-top:1px solid #dee2e6; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# UTILITY - DEVICE HISTORY (local JSON store)
# =============================================================================

def load_history() -> dict:
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return {}

def save_history(history: dict):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

def add_to_history(device_id, date_str, raw_readings, history):
    if device_id not in history:
        history[device_id] = []
    existing_dates = [r["date"] for r in history[device_id]]
    if date_str not in existing_dates:
        history[device_id].append({"date": date_str, **raw_readings})
        history[device_id] = sorted(
            history[device_id], key=lambda x: x["date"])[-30:]
    return history

# =============================================================================
# UTILITY - AUTO FEATURE ENGINEERING FROM RAW INPUTS
# =============================================================================

def compute_features(device_id, date_str, raw_readings, history) -> list:
    """
    Core innovation: technician enters only metric1-9.
    This function automatically computes all 18 model features:
    - 6 raw metrics (metric1,2,4,5,7,9 — metric3,6,8 dropped as in training)
    - 9 rolling statistics from stored device history
    - 3 derived features (device_age_days, month, dayofweek)
    """
    past      = history.get(device_id, [])
    today_row = {"date": date_str, **raw_readings}
    all_rows  = pd.DataFrame(past + [today_row])
    all_rows["date"] = pd.to_datetime(all_rows["date"])
    all_rows  = all_rows.sort_values("date").reset_index(drop=True)

    for col in ALL_RAW:
        if col in all_rows.columns:
            all_rows[col] = pd.to_numeric(
                all_rows[col], errors="coerce").fillna(0)

    # Rolling features with shift(1) to avoid data leakage
    for col in SIGNAL_METRICS:
        if col in all_rows.columns:
            all_rows[f"{col}_roll3_mean"] = (
                all_rows[col].shift(1).rolling(3, min_periods=1).mean())
            all_rows[f"{col}_roll7_mean"] = (
                all_rows[col].shift(1).rolling(7, min_periods=1).mean())
            all_rows[f"{col}_roll7_max"]  = (
                all_rows[col].shift(1).rolling(7, min_periods=1).max())

    all_rows["device_age_days"] = range(len(all_rows))
    all_rows["month"]           = all_rows["date"].dt.month
    all_rows["dayofweek"]       = all_rows["date"].dt.dayofweek
    all_rows = all_rows.fillna(0)

    today = all_rows.iloc[-1]
    return [float(today.get(f, 0.0)) for f in FEATURE_NAMES]

# =============================================================================
# UTILITY - ONNX INFERENCE
# =============================================================================

@st.cache_resource
def load_onnx_session(onnx_path: str):
    if not os.path.exists(onnx_path):
        return None
    return rt.InferenceSession(onnx_path)

def predict_from_features(sess, feature_vector: list) -> float:
    x          = np.array(feature_vector, dtype=np.float32).reshape(1, -1)
    input_name = sess.get_inputs()[0].name
    outputs    = sess.run(None, {input_name: x})
    return float(outputs[1][0][1])

def get_risk(prob: float) -> dict:
    if prob < 0.10:
        return {"level":"Faible",   "color":"#28a745","icon":"[OK]",
                "css":"risk-low",
                "msg":"Fonctionnement normal. Aucune action requise."}
    elif prob < 0.30:
        return {"level":"Modere",   "color":"#ffc107","icon":"[!]",
                "css":"risk-moderate",
                "msg":"Legere deviation detectee. Surveillance recommandee."}
    elif prob < 0.60:
        return {"level":"Eleve",    "color":"#dc3545","icon":"[!!]",
                "css":"risk-high",
                "msg":"Risque significatif. Inspection preventive conseillee."}
    else:
        return {"level":"Critique", "color":"#491217","icon":"[!!!]",
                "css":"risk-critical",
                "msg":"ALERTE : Panne imminente probable. Intervention immediate."}

# =============================================================================
# SUGGESTION 1 — PREDICTION HORIZON INDICATOR
# =============================================================================

def compute_trend(device_id: str, current_prob: float,
                  prediction_history: list) -> dict:
    """
    Analyze the probability trend for a specific device
    across its prediction history in the current session.
    Returns trend direction, consecutive rising days,
    and estimated days before intervention needed.
    """
    # Filter history for this device
    dev_preds = [
        r for r in prediction_history
        if r.get("Device") == device_id
    ]

    if len(dev_preds) < 2:
        return {"trend": "inconnu", "consecutive_rise": 0,
                "horizon_days": None, "slope": 0.0,
                "history_probs": [current_prob]}

    probs = [r["Prob (%)"] / 100.0 for r in dev_preds] + [current_prob]

    # Consecutive rising days
    consecutive = 0
    for i in range(len(probs)-1, 0, -1):
        if probs[i] > probs[i-1]:
            consecutive += 1
        else:
            break

    # Linear slope over last min(7, n) points
    window = probs[-min(7, len(probs)):]
    if len(window) >= 2:
        x = np.arange(len(window), dtype=float)
        slope = float(np.polyfit(x, window, 1)[0])
    else:
        slope = 0.0

    # Estimate days until threshold (0.10) is crossed
    horizon_days = None
    if slope > 0 and current_prob < THRESHOLD:
        days_to_thresh = (THRESHOLD - current_prob) / slope
        horizon_days   = max(1, int(np.ceil(days_to_thresh)))
    elif slope > 0 and current_prob >= THRESHOLD:
        # Already above threshold — estimate days to critical (0.60)
        if current_prob < 0.60:
            days_to_crit = (0.60 - current_prob) / slope
            horizon_days = max(1, int(np.ceil(days_to_crit)))

    trend = "hausse" if slope > 0.005 else (
            "baisse" if slope < -0.005 else "stable")

    return {
        "trend":            trend,
        "consecutive_rise": consecutive,
        "horizon_days":     horizon_days,
        "slope":            slope,
        "history_probs":    probs,
    }

# =============================================================================
# SUGGESTION 2 — PROBABILITY TREND CHART PER DEVICE
# =============================================================================

def make_trend_chart(device_id: str, trend_data: dict,
                     current_date: str) -> go.Figure:
    """
    Line chart showing the evolution of failure probability
    for a specific device across all stored predictions.
    Highlights the degradation curve visually.
    """
    probs = trend_data["history_probs"]
    n     = len(probs)
    dates = [f"J-{n-1-i}" for i in range(n-1)] + ["Aujourd'hui"]

    # Color each point by risk level
    point_colors = []
    for p in probs:
        if p < 0.10:   point_colors.append("#28a745")
        elif p < 0.30: point_colors.append("#ffc107")
        elif p < 0.60: point_colors.append("#dc3545")
        else:          point_colors.append("#491217")

    fig = go.Figure()

    # Shaded risk zones
    fig.add_hrect(y0=0,    y1=0.10, fillcolor="#d4edda", opacity=0.3,
                  line_width=0, annotation_text="Zone normale",
                  annotation_position="right")
    fig.add_hrect(y0=0.10, y1=0.30, fillcolor="#fff3cd", opacity=0.3,
                  line_width=0, annotation_text="Surveillance",
                  annotation_position="right")
    fig.add_hrect(y0=0.30, y1=0.60, fillcolor="#f8d7da", opacity=0.3,
                  line_width=0, annotation_text="Inspection",
                  annotation_position="right")
    fig.add_hrect(y0=0.60, y1=1.00, fillcolor="#721c24", opacity=0.15,
                  line_width=0, annotation_text="Critique",
                  annotation_position="right")

    # Decision threshold line
    fig.add_hline(y=THRESHOLD, line_dash="dash", line_color="#002B5C",
                  line_width=2,
                  annotation_text=f"Seuil alerte ({THRESHOLD*100:.0f}%)",
                  annotation_position="top left")

    # Trend line
    fig.add_trace(go.Scatter(
        x=dates, y=probs,
        mode="lines+markers",
        line=dict(color="#002B5C", width=2.5),
        marker=dict(color=point_colors, size=10, line=dict(color="white",width=1.5)),
        name=f"Probabilite panne — {device_id}",
        hovertemplate="<b>%{x}</b><br>Prob: %{y:.3f} (%{customdata:.1f}%)<extra></extra>",
        customdata=[p*100 for p in probs],
    ))

    # Projection arrow if rising trend
    if trend_data["slope"] > 0.005 and n >= 2:
        proj_val = min(1.0, probs[-1] + trend_data["slope"] * 2)
        fig.add_trace(go.Scatter(
            x=["Aujourd'hui", "J+2 (proj.)"],
            y=[probs[-1], proj_val],
            mode="lines+markers",
            line=dict(color="#fd7e14", width=2, dash="dot"),
            marker=dict(color="#fd7e14", size=8, symbol="arrow-right"),
            name="Projection tendance (+2j)",
        ))

    # Horizon annotation
    if trend_data["horizon_days"] is not None:
        fig.add_annotation(
            x=dates[-1], y=probs[-1],
            text=f"Intervention estimee<br>dans ~{trend_data['horizon_days']} jour(s)",
            showarrow=True, arrowhead=2,
            arrowcolor="#dc3545", arrowwidth=2,
            font=dict(color="#dc3545", size=11, family="Arial"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#dc3545", borderwidth=1,
            ax=40, ay=-50,
        )

    fig.update_layout(
        title=dict(
            text=f"Evolution de la Probabilite de Panne — {device_id}",
            font=dict(size=14, color="#002B5C"),
        ),
        xaxis_title="Jours de mesure",
        yaxis_title="Probabilite de panne",
        yaxis=dict(range=[-0.02, 1.05], tickformat=".0%"),
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.15),
        margin=dict(l=20, r=80, t=50, b=60),
    )
    return fig

# =============================================================================
# UTILITY - FULL RETRAIN PIPELINE
# =============================================================================

def engineer_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Apply full feature engineering to any raw dataframe."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["device", "date"]).reset_index(drop=True)
    df = df.drop(columns=[c for c in DROP_METRICS if c in df.columns],
                 errors="ignore")
    for col in SIGNAL_METRICS:
        df[f"{col}_roll3_mean"] = df.groupby("device")[col].transform(
            lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        df[f"{col}_roll7_mean"] = df.groupby("device")[col].transform(
            lambda x: x.shift(1).rolling(7, min_periods=1).mean())
        df[f"{col}_roll7_max"]  = df.groupby("device")[col].transform(
            lambda x: x.shift(1).rolling(7, min_periods=1).max())
    df["device_age_days"] = df.groupby("device").cumcount()
    df["month"]           = df["date"].dt.month
    df["dayofweek"]       = df["date"].dt.dayofweek
    df = df.drop(columns=["date", "device"])
    return df.fillna(0)


def run_full_pipeline(df_raw, progress_bar, status_text) -> dict:
    """
    Full MLOps pipeline triggered from the Retrain tab.
    Works with any dataset in the same format.
    Automatically selects the best model by AUC-ROC.
    """
    # Step 1: Feature engineering
    status_text.text("Etape 1/7 : Feature engineering...")
    progress_bar.progress(5)
    df_eng      = engineer_features_df(df_raw)
    X           = df_eng.drop(columns=["failure"])
    y           = df_eng["failure"]
    n_failures  = int(y.sum())
    failure_rate= y.mean() * 100

    # Step 2: Split + SMOTE
    status_text.text("Etape 2/7 : Split stratifie + SMOTE...")
    progress_bar.progress(15)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    k        = min(5, max(1, n_failures - 1))
    X_sm, y_sm = SMOTE(random_state=42, k_neighbors=k).fit_resample(
        X_train, y_train)
    X_tr = X_sm.values.astype(np.float32)
    y_tr = y_sm.values
    X_te = X_test.values.astype(np.float32)
    y_te = y_test.values
    scale_pw = max(1.0, (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))

    # Step 3: Train 4 models
    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42,
            class_weight="balanced", n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pw, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="logloss", verbosity=0),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            is_unbalance=True, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1),
    }
    model_results = {}
    for i, (name, model) in enumerate(candidates.items()):
        status_text.text(f"Etape 3/7 : Entrainement {name}...")
        progress_bar.progress(25 + i * 10)
        model.fit(X_tr, y_tr)
        yp  = model.predict_proba(X_te)[:, 1]
        ypr = (yp >= THRESHOLD).astype(int)
        cm  = confusion_matrix(y_te, ypr)
        model_results[name] = {
            "model":     model,
            "auc":       roc_auc_score(y_te, yp),
            "ap":        average_precision_score(y_te, yp),
            "recall":    recall_score(y_te, ypr, zero_division=0),
            "precision": precision_score(y_te, ypr, zero_division=0),
            "f1":        f1_score(y_te, ypr, zero_division=0),
            "tp": int(cm[1,1]), "fp": int(cm[0,1]),
            "fn": int(cm[1,0]), "tn": int(cm[0,0]),
            "proba": yp,
        }

    # Step 4: Select best by AUC
    status_text.text("Etape 4/7 : Selection du meilleur modele par AUC-ROC...")
    progress_bar.progress(68)
    best_name  = max(model_results, key=lambda k: model_results[k]["auc"])
    best       = model_results[best_name]

    comp_rows = [
        {"Modele": n, "AUC-ROC": round(r["auc"],4),
         "AP": round(r["ap"],4), "Recall": round(r["recall"],4),
         "Precision": round(r["precision"],4), "F1": round(r["f1"],4),
         "TP": r["tp"], "FP": r["fp"], "FN": r["fn"], "TN": r["tn"],
         "WINNER": "*** WINNER ***" if n == best_name else ""}
        for n, r in model_results.items()
    ]
    pd.DataFrame(comp_rows).to_csv(COMP_PATH, index=False)

    # Step 5: ONNX export
    status_text.text("Etape 5/7 : Export ONNX...")
    progress_bar.progress(75)
    n_feat = X_tr.shape[1]

    if best_name in ["XGBoost", "LightGBM"]:
        # Retrain with numpy arrays (no named features) for ONNX compatibility
        if best_name == "XGBoost":
            onnx_m = xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                scale_pos_weight=scale_pw, subsample=0.8,
                colsample_bytree=0.8, random_state=42,
                eval_metric="logloss", verbosity=0)
            onnx_m.fit(X_tr, y_tr)
            init_t     = [("float_input", FloatTensorType([None, n_feat]))]
            onnx_proto = convert_xgboost(onnx_m, initial_types=init_t)
        else:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType as FTT
            onnx_m = lgb.LGBMClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                is_unbalance=True, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbose=-1)
            onnx_m.fit(X_tr, y_tr)
            init_t     = [("float_input", FTT([None, n_feat]))]
            onnx_proto = convert_sklearn(onnx_m, initial_types=init_t,
                                         target_opset=12,
                                         options={"zipmap": False})
    else:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType as FTT
        onnx_m     = best["model"]
        init_t     = [("float_input", FTT([None, n_feat]))]
        onnx_proto = convert_sklearn(onnx_m, initial_types=init_t,
                                     target_opset=12,
                                     options={"zipmap": False})

    with open(ONNX_PATH, "wb") as f:
        f.write(onnx_proto.SerializeToString())

    sess_v     = rt.InferenceSession(ONNX_PATH)
    onnx_out   = sess_v.run(None, {sess_v.get_inputs()[0].name: X_te})
    y_p_onnx   = np.array([p[1] for p in onnx_out[1]])
    max_diff   = float(np.abs(
        onnx_m.predict_proba(X_te)[:, 1] - y_p_onnx).max())

    # Step 6: SHAP
    status_text.text("Etape 6/7 : Calcul SHAP...")
    progress_bar.progress(85)
    try:
        if best_name in ["XGBoost", "LightGBM", "RandomForest"]:
            expl      = shap.TreeExplainer(best["model"])
            shap_vals = expl.shap_values(X_test)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        else:
            expl      = shap.LinearExplainer(best["model"], X_sm)
            shap_vals = expl.shap_values(X_test)
        shap_df = pd.DataFrame({
            "feature":       list(X.columns),
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0)
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_df["rank"] = range(1, len(shap_df)+1)
    except Exception:
        shap_df = pd.DataFrame({
            "rank": range(1, len(X.columns)+1),
            "feature": list(X.columns),
            "mean_abs_shap": [0.0]*len(X.columns)
        })
    shap_df.to_csv(SHAP_PATH, index=False)

    # Step 7: MLflow
    status_text.text("Etape 7/7 : Logging MLflow...")
    progress_bar.progress(93)
    mlflow.set_tracking_uri(f"file:{MLFLOW_URI}")
    mlflow.set_experiment("sagemcom_predictive_maintenance")

    mlflow_params = {
        "winner_model": best_name, "n_estimators": 300,
        "max_depth": 6, "learning_rate": 0.05,
        "decision_threshold": THRESHOLD, "smote_k_neighbors": k,
        "test_size": 0.20, "n_features": n_feat,
        "n_rows_input": len(df_raw), "n_failures_input": n_failures,
        "failure_rate_pct": round(failure_rate, 4),
        "scale_pos_weight": round(float(scale_pw), 2),
    }
    mlflow_metrics = {
        "auc_roc": round(best["auc"],4), "average_precision": round(best["ap"],4),
        "recall": round(best["recall"],4), "precision": round(best["precision"],4),
        "f1": round(best["f1"],4),
        "tp": best["tp"], "fp": best["fp"], "fn": best["fn"], "tn": best["tn"],
        "detection_rate_pct": round(best["tp"]/max(y_te.sum(),1)*100, 1),
        "onnx_max_diff": round(max_diff, 10),
    }
    with mlflow.start_run(run_name=f"{best_name}_retrain") as run:
        mlflow.log_params(mlflow_params)
        mlflow.log_metrics(mlflow_metrics)
        mlflow.log_artifact(ONNX_PATH, artifact_path="onnx")
        mlflow.log_artifact(SHAP_PATH, artifact_path="analysis")
        mlflow.log_artifact(COMP_PATH, artifact_path="analysis")
        run_id = run.info.run_id

    # Save config JSONs
    with open(MAPPING_PATH, "w") as f:
        json.dump({"feature_names": list(X.columns),
                   "onnx_mapping": {f"f{i}": n for i,n in enumerate(X.columns)},
                   "n_features": n_feat, "threshold": THRESHOLD,
                   "winner_model": best_name}, f, indent=2)

    with open(METRICS_PATH, "w") as f:
        json.dump({**mlflow_metrics, "model": best_name,
                   "mlflow_run_id": run_id, "threshold": THRESHOLD,
                   "top3_shap_features": shap_df["feature"].head(3).tolist(),
                   "all_model_results": {
                       n: {"auc": round(r["auc"],4),
                           "recall": round(r["recall"],4),
                           "tp": r["tp"], "fn": r["fn"]}
                       for n, r in model_results.items()}
                   }, f, indent=2)

    progress_bar.progress(100)
    status_text.text("Pipeline termine avec succes!")
    return {"best_name": best_name, "best_metrics": best,
            "model_results": model_results,
            "df_comp": pd.DataFrame(comp_rows),
            "shap_df": shap_df, "run_id": run_id,
            "n_failures": n_failures, "failure_rate": failure_rate,
            "max_diff": max_diff, "y_test": y_te}

# =============================================================================
# LOAD ARTIFACTS
# =============================================================================

def load_artifacts():
    sess, metrics, shap_df, comp_df = None, {}, pd.DataFrame(), pd.DataFrame()
    try:
        sess = load_onnx_session(ONNX_PATH)
    except Exception:
        pass
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    if os.path.exists(SHAP_PATH):
        shap_df = pd.read_csv(SHAP_PATH)
    if os.path.exists(COMP_PATH):
        comp_df = pd.read_csv(COMP_PATH)
    return sess, metrics, shap_df, comp_df

# =============================================================================
# GAUGE CHART
# =============================================================================

def make_gauge(prob, risk) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        number={"suffix": " %", "font": {"size": 36, "color": risk["color"]}},
        delta={"reference": THRESHOLD*100,
               "increasing": {"color":"#dc3545"},
               "decreasing": {"color":"#28a745"},
               "suffix": "% vs seuil"},
        gauge={"axis": {"range":[0,100],"tickwidth":1},
               "bar": {"color":risk["color"],"thickness":0.3},
               "steps":[{"range":[0,10],"color":"#d4edda"},
                         {"range":[10,30],"color":"#fff3cd"},
                         {"range":[30,60],"color":"#f8d7da"},
                         {"range":[60,100],"color":"#f5c6cb"}],
               "threshold":{"line":{"color":"#002B5C","width":3},
                             "thickness":0.8,"value":THRESHOLD*100}},
        title={"text": (f"Probabilite de panne<br>"
                        f"<span style='font-size:14px;color:{risk['color']}'>"
                        f"{risk['icon']} Risque {risk['level']}</span>"),
               "font":{"size":17}},
    ))
    fig.update_layout(height=300, margin=dict(l=30,r=30,t=60,b=20),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig

# =============================================================================
# SESSION STATE
# =============================================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "device_history" not in st.session_state:
    st.session_state.device_history = load_history()
if "model_version" not in st.session_state:
    st.session_state.model_version = 0

# =============================================================================
# HEADER
# =============================================================================

_model_label = "Aucun modele charge"
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH) as f:
        _tmp = json.load(f)
    _model_label = (f"Modele actif : {_tmp.get('model','XGBoost')} | "
                    f"AUC-ROC : {_tmp.get('auc_roc','?')} | "
                    f"Seuil de decision : {THRESHOLD*100:.0f}%")

st.markdown(f"""
<div class="main-header" style="display:flex; align-items:center; gap:20px;">
    <img src="https://www.sagemcom.com/sites/default/files/2021-07/Logo%20Sagemcom_1.jpg" alt="Sagemcom Logo"
         width="120">
    <div>
        <h1>Maintenance Predictive - Four CMS | Sagemcom Tunisie</h1>
        <p>{_model_label}</p>
    </div>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# TABS
# =============================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Prediction",
    "Importance Features",
    "Historique Session",
    "Performance Modele",
    "Retrain Pipeline",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 - PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

with tab1:
    sess, metrics, shap_df, comp_df = load_artifacts()

    if sess is None:
        st.warning("Aucun modele ONNX detecte. "
                   "Allez dans l'onglet **Retrain Pipeline** pour entrainer.")
    else:
        st.markdown("""
        <div class="info-box">
        <b>Saisie simplifiee :</b> Entrez uniquement les <b>9 valeurs brutes</b>
        du capteur. L'application calcule automatiquement les 18 features du
        modele (moyennes glissantes 3j/7j, maximum 7j, age machine, mois, jour)
        depuis l'historique stocke localement.
        </div>
        """, unsafe_allow_html=True)

        with st.sidebar:
            st.markdown("## Saisie capteurs (9 valeurs brutes)")
            st.divider()
            device_id = st.text_input("ID Appareil", value="device_001")
            pred_date = st.date_input("Date mesure", value=datetime.date.today())
            st.markdown("### Metriques 1 - 9")
            metric1 = st.number_input("metric1", value=122_000_000, step=100_000)
            metric2 = st.number_input("metric2", value=0, step=1,
                help="Signal fort (normal ~0, critique >2000)")
            metric3 = st.number_input("metric3", value=0, step=1)
            metric4 = st.number_input("metric4", value=0, step=1,
                help="Signal fort (normal ~0, critique >30)")
            metric5 = st.number_input("metric5", value=10, step=1)
            metric6 = st.number_input("metric6", value=0, step=1)
            metric7 = st.number_input("metric7", value=0, step=1,
                help="Signal fort (normal ~0, critique >10)")
            metric8 = st.number_input("metric8", value=0, step=1)
            metric9 = st.number_input("metric9", value=0, step=1)
            st.divider()
            predict_btn      = st.button("Lancer la prediction",
                                         use_container_width=True, type="primary")
            save_history_btn = st.button("Enregistrer dans l'historique",
                                         use_container_width=True)

        raw_readings = {
            "metric1":metric1,"metric2":metric2,"metric3":metric3,
            "metric4":metric4,"metric5":metric5,"metric6":metric6,
            "metric7":metric7,"metric8":metric8,"metric9":metric9,
        }
        date_str  = pred_date.isoformat()
        dev_hist  = st.session_state.device_history.get(device_id, [])

        c1, c2 = st.columns(2)
        c1.info(f"Historique de **{device_id}** : **{len(dev_hist)}** jours")
        c2.info(f"Fenetre rolling disponible : **{min(len(dev_hist),7)}** / 7 jours")

        if save_history_btn:
            st.session_state.device_history = add_to_history(
                device_id, date_str, raw_readings,
                st.session_state.device_history)
            save_history(st.session_state.device_history)
            st.success(f"Mesures du {date_str} enregistrees pour {device_id}.")

        if predict_btn:
            # THE KEY PART: only 9 raw values go in, 18 features come out
            feature_vector = compute_features(
                device_id, date_str, raw_readings,
                st.session_state.device_history)

            prob = predict_from_features(sess, feature_vector)
            risk = get_risk(prob)

            col_g, col_r = st.columns([1, 1])
            with col_g:
                st.plotly_chart(make_gauge(prob, risk),
                                use_container_width=True)
            with col_r:
                st.markdown(f"""
                <div class="{risk['css']}">
                    <h3>{risk['icon']} Risque : {risk['level']}</h3>
                    <p>{risk['msg']}</p>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                ca, cb = st.columns(2)
                ca.metric("Probabilite panne", f"{prob*100:.2f} %")
                cb.metric("Seuil decision",    f"{THRESHOLD*100:.0f} %")
                ca.metric("Decision",
                          "ALERTE" if prob >= THRESHOLD else "Normal")
                cb.metric("Historique dispo", f"{len(dev_hist)} jours")

            st.divider()
            st.markdown("#### Les 18 features calculees automatiquement")
            feat_df = pd.DataFrame({
                "Feature":  FEATURE_NAMES,
                "Valeur":   [round(v, 2) for v in feature_vector],
                "Origine":  (["Saisie brute (metric1,2,4,5,7,9)"] * 6 +
                             ["Calcul auto - rolling 3j"] * 3 +
                             ["Calcul auto - rolling 7j mean"] * 3 +
                             ["Calcul auto - rolling 7j max"] * 3 +
                             ["Calcul auto - age/date"] * 3),
            })
            if not shap_df.empty:
                shap_map = dict(zip(shap_df["feature"],
                                    shap_df["mean_abs_shap"]))
                feat_df["Importance SHAP"] = (
                    feat_df["Feature"].map(shap_map).fillna(0).round(4))

            st.dataframe(feat_df.style.apply(
                lambda row: [
                    "background-color:#196aa7"
                    if "Calcul auto" in str(row.get("Origine",""))
                    else "background-color:#fff9e6"
                ] * len(row), axis=1),
                use_container_width=True, hide_index=True)

            st.session_state.prediction_history.append({
                "Device": device_id, "Date": date_str,
                "metric2": metric2, "metric4": metric4, "metric7": metric7,
                "Prob (%)": round(prob*100, 2),
                "Risque":   risk["level"],
                "Decision": "ALERTE" if prob >= THRESHOLD else "Normal",
            })

            # ── SUGGESTION 1 : Horizon indicator ──────────────────────
            # ── SUGGESTION 2 : Probability trend chart ─────────────────
            st.divider()
            st.markdown("#### Analyse de tendance — Evolution du risque")

            trend_data = compute_trend(
                device_id, prob,
                st.session_state.prediction_history[:-1]  # exclude current
            )

            # Trend summary cards
            tc1, tc2, tc3 = st.columns(3)

            trend_icons = {"hausse": "Tendance : HAUSSE",
                           "baisse": "Tendance : BAISSE",
                           "stable": "Tendance : STABLE",
                           "inconnu": "Tendance : INCONNUE"}
            trend_colors = {"hausse": "#dc3545","baisse":"#28a745",
                            "stable":"#ffc107","inconnu":"#6c757d"}

            tc1.metric(
                "Direction de la tendance",
                trend_icons.get(trend_data["trend"], "?"),
                help="Calculee sur les dernieres predictions de cet appareil")

            tc2.metric(
                "Jours consecutifs en hausse",
                f"{trend_data['consecutive_rise']} jour(s)",
                delta=f"+{trend_data['slope']*100:.2f}%/jour"
                      if trend_data["slope"] > 0 else
                      f"{trend_data['slope']*100:.2f}%/jour",
                delta_color="inverse")

            if trend_data["horizon_days"] is not None:
                if prob < THRESHOLD:
                    tc3.metric(
                        "Horizon avant alerte estimee",
                        f"~{trend_data['horizon_days']} jour(s)",
                        help="Estimation basee sur la pente de tendance actuelle")
                else:
                    tc3.metric(
                        "Horizon avant niveau critique",
                        f"~{trend_data['horizon_days']} jour(s)",
                        help="Estimation basee sur la pente de tendance actuelle")
            else:
                tc3.metric("Horizon", "Non applicable",
                           help="Tendance stable ou insuffisamment de donnees")

            # Contextual recommendation based on trend
            if trend_data["trend"] == "hausse" and trend_data["consecutive_rise"] >= 3:
                st.markdown(f"""
                <div class="risk-high">
                    <b>[!!] Alerte tendance :</b> La probabilite de panne est
                    en hausse depuis <b>{trend_data['consecutive_rise']} jours
                    consecutifs</b> pour l'appareil <b>{device_id}</b>.
                    Intervention preventive recommandee sous
                    <b>{trend_data['horizon_days'] or '?'} jour(s)</b>.
                </div>
                """, unsafe_allow_html=True)
            elif trend_data["trend"] == "hausse" and trend_data["consecutive_rise"] >= 2:
                st.markdown(f"""
                <div class="risk-moderate">
                    <b>[!] Surveillance renforcee :</b> Hausse observee sur
                    {trend_data['consecutive_rise']} jours.
                    Continuer les mesures quotidiennes.
                </div>
                """, unsafe_allow_html=True)
            elif trend_data["trend"] == "baisse":
                st.markdown("""
                <div class="risk-low">
                    <b>[OK] Amelioration :</b> La probabilite de panne diminue.
                    Poursuivre la surveillance normale.
                </div>
                """, unsafe_allow_html=True)

            # Probability trend chart (Suggestion 2)
            if len(trend_data["history_probs"]) >= 2:
                trend_fig = make_trend_chart(device_id, trend_data, date_str)
                st.plotly_chart(trend_fig, use_container_width=True)
            else:
                st.info(
                    "Le graphique de tendance apparaitra a partir de la "
                    "2eme prediction pour cet appareil. "
                    "Enregistrez la mesure et relancez demain.")

            if len(dev_hist) < 7:
                st.info(
                    f"Precision ameliorable : {7-len(dev_hist)} jours "
                    f"supplementaires necessaires pour la fenetre rolling 7j "
                    f"complete. Cliquez sur 'Enregistrer dans l'historique' "
                    f"apres chaque mesure journaliere.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 - SHAP IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════

with tab2:
    _, _, shap_df2, _ = load_artifacts()
    st.markdown("### Importance globale des features (SHAP)")
    if shap_df2.empty:
        st.info("Lancez le pipeline de reentainement pour generer les SHAP.")
    else:
        top = shap_df2.head(10).sort_values("mean_abs_shap")
        colors = ["#002B5C" if i >= 7 else "#4A90D9" for i in range(len(top))]
        fig_s = go.Figure(go.Bar(
            x=top["mean_abs_shap"], y=top["feature"], orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in top["mean_abs_shap"]],
            textposition="outside"))
        fig_s.update_layout(
            title="Top 10 features - Importance SHAP",
            xaxis_title="Valeur SHAP |absolue| moyenne",
            height=380, margin=dict(l=160,r=80,t=50,b=40),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="#eee"))
        c1, c2 = st.columns([3,2])
        with c1:
            st.plotly_chart(fig_s, use_container_width=True)
        with c2:
            st.dataframe(
                shap_df2[["rank","feature","mean_abs_shap"]]
                .style.format({"mean_abs_shap":"{:.4f}"})
                .background_gradient(subset=["mean_abs_shap"], cmap="Blues"),
                use_container_width=True, hide_index=True, height=400)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 - HISTORIQUE SESSION
# ═══════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown("### Historique des predictions - session courante")
    if st.session_state.prediction_history:
        hist_df = pd.DataFrame(st.session_state.prediction_history)
        n_al    = sum(1 for r in st.session_state.prediction_history
                      if r["Decision"] == "ALERTE")
        c1,c2,c3 = st.columns(3)
        c1.metric("Predictions", len(hist_df))
        c2.metric("Alertes", n_al)
        c3.metric("Prob. moyenne", f"{hist_df['Prob (%)'].mean():.2f} %")

        fig_h = px.line(hist_df.reset_index(), x="index", y="Prob (%)",
                        color="Device",
                        title="Evolution de la probabilite de panne")
        fig_h.add_hline(y=THRESHOLD*100, line_dash="dash",
                        line_color="#dc3545",
                        annotation_text=f"Seuil {THRESHOLD*100:.0f}%")
        fig_h.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                             plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_h, use_container_width=True)

        st.dataframe(hist_df.style.apply(
            lambda row: ["background-color:#f8d7da"
                         if row["Decision"]=="ALERTE"
                         else "background-color:#d4edda"]*len(row), axis=1),
            use_container_width=True, hide_index=True)

        if st.button("Effacer l'historique session"):
            st.session_state.prediction_history = []
            st.rerun()

        st.divider()
        st.markdown("### Historique des mesures stockees par appareil")
        dev_list = list(st.session_state.device_history.keys())
        if dev_list:
            sel = st.selectbox("Appareil", dev_list)
            st.dataframe(pd.DataFrame(
                st.session_state.device_history.get(sel,[])),
                use_container_width=True, hide_index=True)
            if st.button(f"Effacer historique de {sel}"):
                del st.session_state.device_history[sel]
                save_history(st.session_state.device_history)
                st.rerun()
        else:
            st.info("Aucun historique de mesures stocke.")
    else:
        st.info("Aucune prediction effectuee dans cette session.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 - PERFORMANCE MODELE
# ═══════════════════════════════════════════════════════════════════════════

with tab4:
    _, metrics4, _, comp_df4 = load_artifacts()
    st.markdown("### Performance du modele actif")
    if not metrics4:
        st.info("Lancez le pipeline pour voir les performances.")
    else:
        winner = metrics4.get("model", "XGBoost")
        st.success(f"Modele actif : **{winner}** | "
                   f"AUC-ROC = **{metrics4.get('auc_roc','?')}** | "
                   f"Seuil = **{THRESHOLD*100:.0f}%**")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("AUC-ROC",  metrics4.get("auc_roc","?"))
        c2.metric("Recall",   metrics4.get("recall","?"))
        c3.metric("Precision",metrics4.get("precision","?"))
        c4.metric("Taux detection",
                  f"{metrics4.get('detection_rate_pct','?')} %")

        st.divider()
        col_cm, col_cmp = st.columns(2)
        with col_cm:
            st.markdown("#### Matrice de confusion")
            tp=metrics4.get("tp",0); fp=metrics4.get("fp",0)
            fn=metrics4.get("fn",0); tn=metrics4.get("tn",0)
            cm_fig = go.Figure(go.Heatmap(
                z=[[tn,fp],[fn,tp]],
                x=["Predit: Normal","Predit: Panne"],
                y=["Reel: Normal","Reel: Panne"],
                colorscale=[[0,"#d4edda"],[0.5,"#fff3cd"],[1,"#dc3545"]],
                text=[[f"TN\n{tn:,}",f"FP\n{fp:,}"],
                      [f"FN\n{fn}",f"TP\n{tp}"]],
                texttemplate="%{text}",
                textfont={"size":15}, showscale=False))
            cm_fig.update_layout(height=260,
                                 margin=dict(l=20,r=20,t=20,b=20),
                                 paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(cm_fig, use_container_width=True)

        with col_cmp:
            st.markdown("#### Comparaison tous les modeles")
            if not comp_df4.empty:
                dcols = [c for c in
                    ["Modele","AUC-ROC","Recall","Precision","TP","FN","WINNER"]
                    if c in comp_df4.columns]
                st.dataframe(
                    comp_df4[dcols]
                    .style.highlight_max(
                        subset=["AUC-ROC","Recall"], color="#d4edda")
                    .format({"AUC-ROC":"{:.4f}","Recall":"{:.4f}",
                             "Precision":"{:.4f}"}),
                    use_container_width=True, hide_index=True)

        allm = metrics4.get("all_model_results", {})
        if allm:
            st.divider()
            st.markdown("#### Classement complet")
            rows = [{"Modele":n,"AUC":round(v["auc"],4),
                     "Recall":round(v["recall"],4),
                     "TP":v["tp"],"FN":v["fn"]}
                    for n,v in allm.items()]
            st.dataframe(pd.DataFrame(rows).sort_values("AUC",ascending=False),
                         use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 - RETRAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

with tab5:
    st.markdown("### Pipeline de reentainement complet")
    st.markdown("""
    <div class="info-box">
    <b>Pipeline MLOps complet :</b> Uploadez n'importe quel CSV au meme format
    (colonnes : <code>date, device, failure, metric1...metric9</code>).
    Le systeme relance automatiquement :
    feature engineering &rarr; SMOTE &rarr; 4 modeles &rarr;
    selection du meilleur par AUC-ROC &rarr; export ONNX &rarr; log MLflow.
    Le modele actif est remplace si un meilleur est trouve.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Option 1 - Dataset original")
    btn_current = st.button(
        "Relancer sur predictive_maintenance_dataset.csv",
        type="secondary", use_container_width=True)

    st.markdown("#### Option 2 - Nouveau dataset")
    uploaded = st.file_uploader(
        "Uploader un CSV (date, device, failure, metric1-9)", type=["csv"])
    btn_new = False
    if uploaded:
        btn_new = st.button(
            f"Lancer le pipeline sur : {uploaded.name}",
            type="primary", use_container_width=True)

    df_to_train = None
    if btn_current:
        if os.path.exists("predictive_maintenance_dataset.csv"):
            df_to_train = pd.read_csv("predictive_maintenance_dataset.csv")
        else:
            st.error("predictive_maintenance_dataset.csv introuvable "
                     "dans le dossier courant.")
    if btn_new and uploaded:
        try:
            df_to_train = pd.read_csv(uploaded)
            required    = {"date","device","failure","metric1","metric2"}
            missing     = required - set(df_to_train.columns)
            if missing:
                st.error(f"Colonnes manquantes : {missing}")
                df_to_train = None
        except Exception as e:
            st.error(f"Erreur lecture CSV : {e}")
            df_to_train = None

    if df_to_train is not None:
        st.markdown("---")
        n_fail_raw = int(df_to_train["failure"].sum())
        st.markdown(
            f"Dataset : **{len(df_to_train):,}** lignes | "
            f"**{n_fail_raw}** pannes | "
            f"Taux : **{df_to_train['failure'].mean()*100:.4f} %**")

        prog = st.progress(0)
        stxt = st.empty()

        try:
            results = run_full_pipeline(df_to_train, prog, stxt)
            st.session_state.model_version += 1
            load_onnx_session.clear()

            winner   = results["best_name"]
            best_met = results["best_metrics"]

            st.success(
                f"Pipeline termine ! Modele gagnant : **{winner}** "
                f"(AUC-ROC = {round(best_met['auc'],4)})")

            r1,r2,r3,r4 = st.columns(4)
            r1.metric("Modele gagnant", winner)
            r2.metric("AUC-ROC",        round(best_met["auc"],4))
            r3.metric("Recall",         round(best_met["recall"],4))
            r4.metric("Pannes detectees",
                      f"{best_met['tp']}/{int(results['y_test'].sum())}")

            st.markdown("#### Classement des modeles")
            st.dataframe(
                results["df_comp"][
                    ["Modele","AUC-ROC","AP","Recall",
                     "Precision","TP","FN","WINNER"]]
                .style.highlight_max(
                    subset=["AUC-ROC","Recall"], color="#d4edda"),
                use_container_width=True, hide_index=True)

            st.markdown("#### Top 5 features SHAP")
            st.dataframe(
                results["shap_df"].head(5)[["rank","feature","mean_abs_shap"]]
                .style.format({"mean_abs_shap":"{:.4f}"}),
                use_container_width=True, hide_index=True)

            st.info(f"MLflow Run ID : `{results['run_id']}` | "
                    f"Parité ONNX max diff : `{results['max_diff']:.2e}` | "
                    f"UI : `mlflow ui --backend-store-uri {MLFLOW_URI}`")

        except Exception as e:
            st.error(f"Erreur pipeline : {e}")
            import traceback
            st.code(traceback.format_exc())

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("""
<div class="footer">
    Sagemcom Tunisie | PFE 2025 | Ferjani Moemen |
    Encadrant : JAZI Abdelhamid |
    Stack : XGBoost / LightGBM / ONNX / MLflow / Streamlit
</div>
""", unsafe_allow_html=True)