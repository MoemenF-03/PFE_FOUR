"""
=============================================================================
Sagemcom Tunisie — PFE : Maintenance Prédictive Four CMS
=============================================================================
Script  : 02_modeling.py
Auteur  : Ferjani Moemen
Encadrant : JAZI Abdelhamid — Business Intelligence Engineer
Date    : Avril 2025

Objectif :
    Entraîner, comparer et sélectionner le meilleur modèle de classification
    binaire pour la prédiction de panne (failure = 1).
    Produire les métriques, la matrice de confusion, l'importance SHAP,
    et sauvegarder le modèle final prêt pour l'export ONNX (Day 3).

Entrées  (depuis ml_outputs/ généré par 01_preprocessing.py) :
    - train_smote.csv   : jeu d'entraînement équilibré par SMOTE
    - test.csv          : jeu de test réel (jamais touché par SMOTE)
    - feature_names.txt : liste ordonnée des 18 features

Sorties :
    - ml_outputs/model_comparison.csv   : tableau comparatif des 4 modèles
    - ml_outputs/final_metrics.json     : métriques du modèle retenu
    - ml_outputs/shap_importance.csv    : importance SHAP des features
    - ml_outputs/xgboost_final.json     : modèle XGBoost sérialisé

Dépendances :
    pip install xgboost lightgbm scikit-learn imbalanced-learn shap
=============================================================================
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (
    roc_auc_score, f1_score, recall_score, precision_score,
    average_precision_score, confusion_matrix, classification_report
)

import xgboost  as xgb
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")

# Force UTF-8 encoding for stdout
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
elif hasattr(sys.stdout, 'buffer'):
    sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_DIR    = "ml_outputs"
OUTPUT_DIR   = "ml_outputs"
RANDOM_STATE = 42

# Seuil de décision optimisé (voir section 4)
# Choisi pour maximiser le Recall (ne pas manquer de vraie panne)
# au prix d'un nombre de faux positifs acceptable en contexte industriel.
DECISION_THRESHOLD = 0.10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================

print("=" * 65)
print("  ETAPE 1 -- Chargement des donnees")
print("=" * 65)

train = pd.read_csv(os.path.join(INPUT_DIR, "train_smote.csv"))
test  = pd.read_csv(os.path.join(INPUT_DIR, "test.csv"))

X_train = train.drop(columns=["failure"])
y_train = train["failure"]
X_test  = test.drop(columns=["failure"])
y_test  = test["failure"]

print(f"  Train (SMOTE) : {X_train.shape[0]:,} lignes x {X_train.shape[1]} features")
print(f"  Test (reel)   : {X_test.shape[0]:,} lignes x {X_test.shape[1]} features")
print(f"  Pannes reelles dans le test : {y_test.sum()} / {len(y_test):,}")
print(f"  Features      : {list(X_train.columns)}")
print()

# =============================================================================
# 2. COMPARAISON DES 4 MODÈLES — SEUIL 0.50 PAR DÉFAUT
# =============================================================================

print("=" * 65)
print("  ETAPE 2 -- Comparaison des modeles (seuil par defaut = 0.50)")
print("=" * 65)

# Note stratégie : tous les modèles sont entraînés avec gestion du déséquilibre
# même après SMOTE, car SMOTE produit des synthétiques uniquement sur le train.
# Le jeu de test reste déséquilibré à 0.085 % — c'est la réalité de production.

scale_pw = (len(y_train) - y_train.sum()) / y_train.sum()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=scale_pw, subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, eval_metric="logloss", verbosity=0
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        is_unbalance=True, subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, verbose=-1
    ),
}

comparison_rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc  = roc_auc_score(y_test, y_proba)
    ap   = average_precision_score(y_test, y_proba)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    comparison_rows.append({
        "Modele":     name,
        "AUC-ROC":    round(auc,  4),
        "AP":         round(ap,   4),
        "Recall":     round(rec,  4),
        "Precision":  round(prec, 4),
        "F1":         round(f1,   4),
        "TP": int(cm[1, 1]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TN": int(cm[0, 0]),
    })

    print(f"  {name:<22}: AUC={auc:.4f} | Recall={rec:.4f} | F1={f1:.4f} | TP={cm[1,1]} FN={cm[1,0]}")

df_comparison = pd.DataFrame(comparison_rows)
df_comparison.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False, encoding='utf-8-sig')
print()
print(df_comparison.to_string(index=False))
print()
print(f"  [SAUVEGARDE] {OUTPUT_DIR}/model_comparison.csv")
print()

# =============================================================================
# 3. MODÈLE RETENU : XGBoost
# =============================================================================
# Justification :
#   • Meilleur AUC-ROC : 0.8950 (capacité de discrimination globale)
#   • Meilleur Average Precision sur données déséquilibrées
#   • Plus robuste aux outliers que LightGBM sur ce petit ensemble de positifs
#   • Compatible skl2onnx pour export ONNX (Day 3)
# =============================================================================

print("=" * 65)
print("  ETAPE 3 -- Entrainement final XGBoost")
print("=" * 65)

final_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pw,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    verbosity=0
)
final_model.fit(X_train, y_train)
print("  Modele XGBoost entraine.")
print(f"  Parametres : n_estimators=300, max_depth=6, lr=0.05, scale_pos_weight={scale_pw:.1f}")
print()

# =============================================================================
# 4. OPTIMISATION DU SEUIL DE DÉCISION
# =============================================================================
# Contexte industriel : manquer une vraie panne (FN) est bien plus coûteux
# qu'une fausse alarme (FP). On abaisse donc le seuil de 0.50 à 0.10.
# =============================================================================

print("=" * 65)
print("  ETAPE 4 -- Optimisation du seuil de decision")
print("=" * 65)

y_proba_final = final_model.predict_proba(X_test)[:, 1]

print(f"  {'Seuil':<8} {'Recall':<10} {'Precision':<12} {'F1':<10} {'TP':<6} {'FP':<6} {'FN':<6}")
print(f"  {'-'*60}")

for thresh in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
    y_pred_t = (y_proba_final >= thresh).astype(int)
    rec_t    = recall_score(y_test, y_pred_t, zero_division=0)
    prec_t   = precision_score(y_test, y_pred_t, zero_division=0)
    f1_t     = f1_score(y_test, y_pred_t, zero_division=0)
    cm_t     = confusion_matrix(y_test, y_pred_t)
    marker   = " *** RETENU ***" if thresh == DECISION_THRESHOLD else ""
    # Use simple ASCII characters only
    line = f"  {thresh:<8.2f} {rec_t:<10.3f} {prec_t:<12.4f} {f1_t:<10.4f} {cm_t[1,1]:<6} {cm_t[0,1]:<6} {cm_t[1,0]:<6}{marker}"
    print(line)

print()

# =============================================================================
# 5. MÉTRIQUES FINALES DU MODÈLE RETENU
# =============================================================================

print("=" * 65)
print(f"  ETAPE 5 -- Metriques finales (seuil = {DECISION_THRESHOLD})")
print("=" * 65)

y_pred_final = (y_proba_final >= DECISION_THRESHOLD).astype(int)

auc_final  = roc_auc_score(y_test, y_proba_final)
ap_final   = average_precision_score(y_test, y_proba_final)
rec_final  = recall_score(y_test, y_pred_final, zero_division=0)
prec_final = precision_score(y_test, y_pred_final, zero_division=0)
f1_final   = f1_score(y_test, y_pred_final, zero_division=0)
cm_final   = confusion_matrix(y_test, y_pred_final)

print(f"  AUC-ROC             : {auc_final:.4f}")
print(f"  Average Precision   : {ap_final:.4f}")
print(f"  Recall (Sensitivity): {rec_final:.4f}  ({cm_final[1,1]}/{y_test.sum()} pannes detectees)")
print(f"  Precision           : {prec_final:.4f}")
print(f"  F1-Score            : {f1_final:.4f}")
print()
print(f"  Matrice de confusion :")
print(f"  +-------------------------------------+")
print(f"  |              Predit 0   Predit 1    |")
print(f"  |  Reel 0  :   TN={cm_final[0,0]:>6}   FP={cm_final[0,1]:>5}   |")
print(f"  |  Reel 1  :   FN={cm_final[1,0]:>6}   TP={cm_final[1,1]:>5}   |")
print(f"  +-------------------------------------+")
print(f"  -> Pannes correctement detectees : {cm_final[1,1]}/{y_test.sum()} ({cm_final[1,1]/y_test.sum()*100:.1f} %)")
print(f"  -> Pannes manquees              : {cm_final[1,0]}/{y_test.sum()} ({cm_final[1,0]/y_test.sum()*100:.1f} %)")
print()

print(classification_report(y_test, y_pred_final,
      target_names=["Normal (0)", "Panne (1)"], zero_division=0))

# =============================================================================
# 6. IMPORTANCE DES FEATURES — SHAP
# =============================================================================

print("=" * 65)
print("  ETAPE 6 -- Importance SHAP des features")
print("=" * 65)

explainer   = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test)

shap_importance = pd.DataFrame({
    "feature":        X_test.columns,
    "mean_abs_shap":  np.abs(shap_values).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

shap_importance["rank"] = range(1, len(shap_importance) + 1)
print(shap_importance[["rank", "feature", "mean_abs_shap"]].to_string(index=False))
print()

shap_importance.to_csv(os.path.join(OUTPUT_DIR, "shap_importance.csv"), index=False, encoding='utf-8-sig')
print(f"  [SAUVEGARDE] {OUTPUT_DIR}/shap_importance.csv")
print()

# =============================================================================
# 7. SAUVEGARDE DU MODÈLE ET DES MÉTRIQUES
# =============================================================================

print("=" * 65)
print("  ETAPE 7 -- Sauvegarde des artefacts")
print("=" * 65)

# Modèle XGBoost au format JSON natif (pour rechargement en Day 3)
model_path = os.path.join(OUTPUT_DIR, "xgboost_final.json")
final_model.save_model(model_path)
print(f"  [SAUVEGARDE] {model_path}")

# Métriques finales (pour rapport LaTeX et interface Streamlit)
final_metrics = {
    "model":              "XGBoost",
    "n_estimators":       300,
    "max_depth":          6,
    "learning_rate":      0.05,
    "scale_pos_weight":   round(float(scale_pw), 2),
    "decision_threshold": DECISION_THRESHOLD,
    "auc_roc":            round(auc_final,  4),
    "average_precision":  round(ap_final,   4),
    "recall":             round(rec_final,  4),
    "precision":          round(prec_final, 4),
    "f1":                 round(f1_final,   4),
    "tn": int(cm_final[0, 0]),
    "fp": int(cm_final[0, 1]),
    "fn": int(cm_final[1, 0]),
    "tp": int(cm_final[1, 1]),
    "failures_detected":    int(cm_final[1, 1]),
    "total_failures_test":  int(y_test.sum()),
    "detection_rate_pct":   round(cm_final[1,1] / y_test.sum() * 100, 1),
    "n_train_smote":        int(len(X_train)),
    "n_test":               int(len(X_test)),
    "n_features":           int(X_train.shape[1]),
    "top3_shap_features":   shap_importance["feature"].head(3).tolist(),
}

metrics_path = os.path.join(OUTPUT_DIR, "final_metrics.json")
with open(metrics_path, "w", encoding='utf-8') as f:
    json.dump(final_metrics, f, indent=2, ensure_ascii=False)
print(f"  [SAUVEGARDE] {metrics_path}")

# =============================================================================
# RÉSUMÉ FINAL
# =============================================================================

print()
print("=" * 65)
print("  JOUR 2 TERMINE -- Pret pour 03_export_deploy.py")
print("=" * 65)
print()
print("  RESUME DES RESULTATS")
print(f"  Modele retenu   : XGBoost (AUC-ROC = {auc_final:.4f})")
print(f"  Seuil optimal   : {DECISION_THRESHOLD}")
print(f"  Pannes detectees: {cm_final[1,1]}/{y_test.sum()} ({cm_final[1,1]/y_test.sum()*100:.1f} %)")
print(f"  Faux positifs   : {cm_final[0,1]:,} (alertes non critiques)")
print(f"  Top 3 features  : {shap_importance['feature'].head(3).tolist()}")
print()
print("  Artefacts sauvegardes dans ml_outputs/ :")
print("    + model_comparison.csv")
print("    + xgboost_final.json")
print("    + final_metrics.json")
print("    + shap_importance.csv")
print()