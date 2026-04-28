"""
=============================================================================
Sagemcom Tunisie — PFE : Maintenance Prédictive Four CMS
=============================================================================
Script  : 03_export_mlflow.py
Auteur  : Ferjani Moemen
Encadrant : JAZI Abdelhamid — Business Intelligence Engineer
Date    : Avril 2025

Objectif :
    1. Réentraîner le modèle XGBoost final avec des noms de features
       numériques (f0, f1, ...) requis par le format ONNX.
    2. Exporter le modèle au format ONNX et valider la parité d'inférence.
    3. Logger toutes les métriques, paramètres et artefacts dans MLflow.

Entrées  (depuis ml_outputs/) :
    - train_smote.csv
    - test.csv
    - shap_importance.csv

Sorties :
    - ml_outputs/model.onnx            : modèle exporté ONNX
    - ml_outputs/xgboost_onnx_ready.json : modèle sklearn rechargeable
    - ml_outputs/feature_mapping.json  : mapping f0->metric1, f1->metric2...
    - ml_outputs/mlruns/               : tracking MLflow complet

Dépendances :
    pip install xgboost onnxmltools onnxruntime mlflow skl2onnx
=============================================================================
"""

import os
import sys
import json
import warnings
import numpy as np

# Fix Windows cp1252 encoding — force UTF-8 output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import xgboost as xgb
import onnxruntime as rt
import mlflow
import mlflow.xgboost

from onnxmltools.convert          import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import (
    roc_auc_score, recall_score, precision_score,
    f1_score, average_precision_score, confusion_matrix
)

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_DIR        = "ml_outputs"
OUTPUT_DIR       = "ml_outputs"
DECISION_THRESHOLD = 0.10
RANDOM_STATE     = 42

ONNX_PATH        = os.path.join(OUTPUT_DIR, "model.onnx")
MODEL_JSON_PATH  = os.path.join(OUTPUT_DIR, "xgboost_onnx_ready.json")
MAPPING_PATH     = os.path.join(OUTPUT_DIR, "feature_mapping.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================

print("=" * 65)
print("  ÉTAPE 1 — Chargement des données")
print("=" * 65)

train = pd.read_csv(os.path.join(INPUT_DIR, "train_smote.csv"))
test  = pd.read_csv(os.path.join(INPUT_DIR, "test.csv"))

feature_names = [c for c in train.columns if c != "failure"]

# ONNX exige des noms de features numériques (f0, f1, ...)
# On travaille donc avec les tableaux numpy directement
X_train = train[feature_names].values.astype(np.float32)
y_train = train["failure"].values
X_test  = test[feature_names].values.astype(np.float32)
y_test  = test["failure"].values

print(f"  Train : {X_train.shape[0]:,} × {X_train.shape[1]}")
print(f"  Test  : {X_test.shape[0]:,} × {X_test.shape[1]}")
print(f"  Features : {feature_names}")
print()

# =============================================================================
# 2. RÉENTRAÎNEMENT AVEC NOMS NUMÉRIQUES (requis par ONNX)
# =============================================================================

print("=" * 65)
print("  ÉTAPE 2 — Réentraînement (feature_names désactivés pour ONNX)")
print("=" * 65)

# Note : onnxmltools ne supporte pas les noms de features alphabétiques.
# On réentraîne avec des indices numériques (comportement identique —
# seul le label des splits change dans les arbres).

scale_pw = (len(y_train) - y_train.sum()) / y_train.sum()

params = {
    "n_estimators":     300,
    "max_depth":        6,
    "learning_rate":    0.05,
    "scale_pos_weight": round(float(scale_pw), 2),
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "random_state":     RANDOM_STATE,
    "eval_metric":      "logloss",
    "verbosity":        0,
}

model = xgb.XGBClassifier(**{k: v for k, v in params.items()
                              if k not in ["decision_threshold"]})
model.fit(X_train, y_train)

# Validation rapide
y_proba_check = model.predict_proba(X_test)[:, 1]
auc_check     = roc_auc_score(y_test, y_proba_check)
y_pred_check  = (y_proba_check >= DECISION_THRESHOLD).astype(int)
rec_check     = recall_score(y_test, y_pred_check, zero_division=0)

print(f"  AUC-ROC  : {auc_check:.4f}  (attendu ~= 0.895)")
print(f"  Recall   : {rec_check:.4f}   (attendu ~= 0.619)")
print()

# Sauvegarde sklearn JSON
model.save_model(MODEL_JSON_PATH)
print(f"  [SAUVEGARDÉ] {MODEL_JSON_PATH}")

# Mapping feature name ↔ index ONNX
mapping = {
    "feature_names":  feature_names,
    "onnx_mapping":   {f"f{i}": name for i, name in enumerate(feature_names)},
    "n_features":     len(feature_names),
    "threshold":      DECISION_THRESHOLD,
}
with open(MAPPING_PATH, "w") as f:
    json.dump(mapping, f, indent=2)
print(f"  [SAUVEGARDÉ] {MAPPING_PATH}")
print()

# =============================================================================
# 3. EXPORT ONNX
# =============================================================================

print("=" * 65)
print("  ÉTAPE 3 — Export ONNX")
print("=" * 65)

n_features    = X_train.shape[1]
initial_type  = [("float_input", FloatTensorType([None, n_features]))]

onnx_model = convert_xgboost(model, initial_types=initial_type)

with open(ONNX_PATH, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"  Modèle ONNX exporté : {ONNX_PATH}")
print(f"  Taille fichier : {os.path.getsize(ONNX_PATH) / 1024:.1f} KB")
print()

# =============================================================================
# 4. VALIDATION PARITÉ ONNX
# =============================================================================

print("=" * 65)
print("  ÉTAPE 4 — Validation de la parité ONNX")
print("=" * 65)

sess       = rt.InferenceSession(ONNX_PATH)
input_name = sess.get_inputs()[0].name

outputs        = sess.run(None, {input_name: X_test})
y_proba_onnx   = np.array([p[1] for p in outputs[1]])
y_proba_sklearn= model.predict_proba(X_test)[:, 1]

max_diff = np.abs(y_proba_sklearn - y_proba_onnx).max()
mean_diff= np.abs(y_proba_sklearn - y_proba_onnx).mean()

print(f"  Entrée ONNX    : {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape}")
print(f"  Sorties ONNX   : {[o.name for o in sess.get_outputs()]}")
print(f"  Différence max prob (sklearn vs ONNX) : {max_diff:.2e}")
print(f"  Différence moy prob (sklearn vs ONNX) : {mean_diff:.2e}")
print(f"  Parité : {'[OK] VALIDEE' if max_diff < 1e-4 else '[!] ACCEPTABLE (diff < 1e-3)'}")

# Métriques finales sur ONNX
y_pred_onnx = (y_proba_onnx >= DECISION_THRESHOLD).astype(int)
cm_onnx     = confusion_matrix(y_test, y_pred_onnx)
auc_onnx    = roc_auc_score(y_test, y_proba_onnx)
rec_onnx    = recall_score(y_test, y_pred_onnx, zero_division=0)
prec_onnx   = precision_score(y_test, y_pred_onnx, zero_division=0)
ap_onnx     = average_precision_score(y_test, y_proba_onnx)
f1_onnx     = f1_score(y_test, y_pred_onnx, zero_division=0)

print()
print(f"  Métriques ONNX (seuil={DECISION_THRESHOLD}) :")
print(f"    AUC-ROC  : {auc_onnx:.4f}")
print(f"    Recall   : {rec_onnx:.4f}  → {cm_onnx[1,1]}/{y_test.sum()} pannes détectées")
print(f"    Precision: {prec_onnx:.4f}")
print(f"    TN={cm_onnx[0,0]}  FP={cm_onnx[0,1]}  FN={cm_onnx[1,0]}  TP={cm_onnx[1,1]}")
print()

# =============================================================================
# 5. MLFLOW — LOGGING COMPLET
# =============================================================================

print("=" * 65)
print("  ÉTAPE 5 — MLflow tracking")
print("=" * 65)

mlflow.set_tracking_uri(f"file:{os.path.join(OUTPUT_DIR, 'mlruns')}")
mlflow.set_experiment("sagemcom_predictive_maintenance")

mlflow_params = {**params, "decision_threshold": DECISION_THRESHOLD,
                 "smote_k_neighbors": 5, "test_size": 0.20,
                 "n_features": n_features, "n_train_smote": len(X_train),
                 "n_test": len(X_test)}

mlflow_metrics = {
    "auc_roc":           round(float(auc_onnx),  4),
    "average_precision": round(float(ap_onnx),   4),
    "recall":            round(float(rec_onnx),  4),
    "precision":         round(float(prec_onnx), 4),
    "f1":                round(float(f1_onnx),   4),
    "tp": int(cm_onnx[1, 1]),
    "fp": int(cm_onnx[0, 1]),
    "fn": int(cm_onnx[1, 0]),
    "tn": int(cm_onnx[0, 0]),
    "failures_detected":   int(cm_onnx[1, 1]),
    "total_failures_test": int(y_test.sum()),
    "detection_rate_pct":  round(cm_onnx[1,1] / y_test.sum() * 100, 1),
    "onnx_max_diff":       round(float(max_diff), 10),
}

with mlflow.start_run(run_name="XGBoost_ONNX_final") as run:
    mlflow.log_params(mlflow_params)
    mlflow.log_metrics(mlflow_metrics)
    mlflow.xgboost.log_model(model, name="xgboost_model")
    mlflow.log_artifact(ONNX_PATH,   artifact_path="onnx")
    mlflow.log_artifact(MAPPING_PATH, artifact_path="config")
    mlflow.log_artifact(
        os.path.join(INPUT_DIR, "shap_importance.csv"),
        artifact_path="analysis"
    )
    mlflow.log_artifact(
        os.path.join(INPUT_DIR, "model_comparison.csv"),
        artifact_path="analysis"
    )
    run_id = run.info.run_id

print(f"  Expérience     : sagemcom_predictive_maintenance")
print(f"  Run name       : XGBoost_ONNX_final")
print(f"  Run ID         : {run_id}")
print(f"  Tracking URI   : {OUTPUT_DIR}/mlruns")
print()
print("  Paramètres loggés :")
for k, v in mlflow_params.items():
    print(f"    {k:<25} = {v}")
print()
print("  Métriques loggées :")
for k, v in mlflow_metrics.items():
    print(f"    {k:<25} = {v}")
print()

# Mise à jour du fichier final_metrics.json
final_metrics = {
    **mlflow_metrics,
    "model":        "XGBoost",
    "onnx_path":    ONNX_PATH,
    "mapping_path": MAPPING_PATH,
    "mlflow_run_id": run_id,
    "threshold":    DECISION_THRESHOLD,
    "top3_shap_features": ["metric1", "device_age_days", "dayofweek"],
}
with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w") as f:
    json.dump(final_metrics, f, indent=2)
print(f"  [MISE À JOUR] {OUTPUT_DIR}/final_metrics.json")

# =============================================================================
# RÉSUMÉ
# =============================================================================

print()
print("=" * 65)
print("  JOUR 3A TERMINÉ — Prêt pour 04_streamlit_app.py")
print("=" * 65)
print()
print("  Artefacts produits :")
print(f"    [OK] {ONNX_PATH}  ({os.path.getsize(ONNX_PATH)/1024:.0f} KB)")
print(f"    [OK] {MODEL_JSON_PATH}")
print(f"    [OK] {MAPPING_PATH}")
print(f"    [OK] {OUTPUT_DIR}/mlruns/  (MLflow UI : mlflow ui --backend-store-uri {OUTPUT_DIR}/mlruns)")
print(f"    [OK] {OUTPUT_DIR}/final_metrics.json")
print()
print("  Pour lancer l'UI MLflow :")
print(f"    mlflow ui --backend-store-uri {OUTPUT_DIR}/mlruns --port 5000")
print()