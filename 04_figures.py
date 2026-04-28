"""
=============================================================================
Sagemcom Tunisie - PFE : Maintenance Predictive Four CMS
=============================================================================
Script  : 04_figures.py
Auteur  : Ferjani Moemen
Encadrant : JAZI Abdelhamid - Business Intelligence Engineer
Date    : Avril 2025

Objectif :
    Generer toutes les figures academiques necessaires pour le rapport PFE :
    Fig 1 : Matrice de correlation
    Fig 2 : Courbes ROC (comparaison 3 modeles + point operation XGBoost)
    Fig 3 : Courbes Precision-Rappel
    Fig 4 : Courbe d'apprentissage XGBoost
    Fig 5 : Importance SHAP (bar chart)
    Fig 6 : Analyse du seuil de decision

Sorties :
    ml_outputs/figures/fig1_correlation_matrix.png
    ml_outputs/figures/fig2_roc_curves.png
    ml_outputs/figures/fig3_pr_curves.png
    ml_outputs/figures/fig4_learning_curve.png
    ml_outputs/figures/fig5_shap_importance.png
    ml_outputs/figures/fig6_threshold_analysis.png

Dependances :
    pip install matplotlib seaborn xgboost lightgbm scikit-learn
                imbalanced-learn pandas numpy
=============================================================================
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.metrics         import (roc_curve, auc, precision_recall_curve,
                                     confusion_matrix, recall_score,
                                     precision_score, f1_score)
from sklearn.model_selection import train_test_split
from imblearn.over_sampling  import SMOTE
import xgboost  as xgb
import lightgbm as lgb

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_CSV  = "predictive_maintenance_dataset.csv"
SHAP_CSV   = "ml_outputs/shap_importance.csv"
FIG_DIR    = "ml_outputs/figures"
os.makedirs(FIG_DIR, exist_ok=True)

SIGNAL     = ["metric2", "metric4", "metric7"]
DROP       = ["metric3", "metric6", "metric8"]
PRIMARY    = "#002B5C"
ACCENT     = "#4A90D9"
DANGER     = "#dc3545"
SUCCESS    = "#28a745"
ORANGE     = "#fd7e14"
GRAY       = "#6c757d"

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})

# =============================================================================
# STEP 1 — DATA PREPARATION
# =============================================================================

print("=" * 65)
print("  ETAPE 1 - Preparation des donnees")
print("=" * 65)

df = pd.read_csv(INPUT_CSV)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["device", "date"]).reset_index(drop=True)
df.drop(columns=DROP, inplace=True, errors="ignore")

for col in SIGNAL:
    df[f"{col}_roll3_mean"] = df.groupby("device")[col].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    df[f"{col}_roll7_mean"] = df.groupby("device")[col].transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    df[f"{col}_roll7_max"]  = df.groupby("device")[col].transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).max())

df["device_age_days"] = df.groupby("device").cumcount()
df["month"]           = df["date"].dt.month
df["dayofweek"]       = df["date"].dt.dayofweek
df.drop(columns=["date", "device"], inplace=True)
df.fillna(0, inplace=True)

X_full = df.drop(columns=["failure"]).values.astype(np.float32)
y_full = df["failure"].values

X_tr, X_te, y_tr, y_te = train_test_split(
    X_full, y_full, test_size=0.20, stratify=y_full, random_state=42)
X_sm, y_sm = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_tr, y_tr)
sw = (len(y_sm) - y_sm.sum()) / y_sm.sum()

print(f"  Train SMOTE : {X_sm.shape[0]:,} | Test : {X_te.shape[0]:,}")
print(f"  Pannes dans test : {int(y_te.sum())}")
print()

# Train models (lightweight versions for figure generation speed)
print("  Entrainement des modeles (figures uniquement)...")
m_xgb = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, scale_pos_weight=sw,
    random_state=42, verbosity=0, eval_metric="logloss")
m_xgb.fit(X_sm, y_sm)
p_xgb = m_xgb.predict_proba(X_te)[:, 1]
print("  [OK] XGBoost")

m_lgb = lgb.LGBMClassifier(
    n_estimators=200, is_unbalance=True, random_state=42,
    verbose=-1, n_jobs=1)
m_lgb.fit(X_sm, y_sm)
p_lgb = m_lgb.predict_proba(X_te)[:, 1]
print("  [OK] LightGBM")

m_lr  = LogisticRegression(
    max_iter=200, random_state=42, class_weight="balanced",
    solver="saga", n_jobs=-1)
m_lr.fit(X_sm, y_sm)
p_lr  = m_lr.predict_proba(X_te)[:, 1]
print("  [OK] Logistic Regression")
print()

probas = {
    "XGBoost (retenu)":    p_xgb,
    "LightGBM":            p_lgb,
    "Logistic Regression": p_lr,
}
pal    = [PRIMARY, ORANGE, GRAY]
styles = ["-", "--", ":"]
lws    = [3, 2, 1.8]

# =============================================================================
# FIGURE 1 — CORRELATION MATRIX
# =============================================================================

print("=" * 65)
print("  FIGURE 1 - Matrice de correlation")
print("=" * 65)

corr_cols = [
    "metric1","metric2","metric4","metric5","metric7","metric9",
    "metric2_roll7_max","metric4_roll7_max","metric7_roll7_max",
    "device_age_days","failure"
]
corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
fig.patch.set_facecolor("white")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r",
            center=0, vmin=-1, vmax=1,
            linewidths=0.5, linecolor="#dee2e6",
            annot_kws={"size": 9, "weight": "bold"},
            ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title(
    "Matrice de Correlation - Features vs Failure\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=13, fontweight="bold", color=PRIMARY, pad=15)

# Highlight failure row/col in red
n = len(corr.columns)
for i, label in enumerate(corr.columns):
    if label == "failure":
        ax.get_xticklabels()[i].set_color(DANGER)
        ax.get_xticklabels()[i].set_weight("bold")
        ax.get_yticklabels()[n - 1 - i].set_color(DANGER)
        ax.get_yticklabels()[n - 1 - i].set_weight("bold")

plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig1_correlation_matrix.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# FIGURE 2 — ROC CURVES
# =============================================================================

print("=" * 65)
print("  FIGURE 2 - Courbes ROC")
print("=" * 65)

fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")
ax.plot([0,1],[0,1],"k--",alpha=0.4,lw=1.5,label="Aleatoire (AUC = 0.50)")

for (name, proba), c, s, lw in zip(probas.items(), pal, styles, lws):
    fpr, tpr, _ = roc_curve(y_te, proba)
    roc_auc     = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=c, lw=lw, linestyle=s,
            label=f"{name}  (AUC = {roc_auc:.4f})")

# Operating point for XGBoost at threshold=0.10
y_pred = (p_xgb >= 0.10).astype(int)
cm     = confusion_matrix(y_te, y_pred)
op_fpr = cm[0,1] / (cm[0,0] + cm[0,1] + 1e-9)
op_tpr = cm[1,1] / (cm[1,0] + cm[1,1] + 1e-9)
ax.scatter([op_fpr],[op_tpr], color=DANGER, s=200, zorder=7, marker="*",
           label=f"Point operation XGBoost (seuil=0.10)\n"
                 f"TPR={op_tpr:.3f}   FPR={op_fpr:.3f}")

ax.set_xlabel("Taux de Faux Positifs (FPR)", fontsize=12)
ax.set_ylabel("Taux de Vrais Positifs (Recall / TPR)", fontsize=12)
ax.set_title(
    "Courbes ROC - Comparaison des Modeles\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=12, fontweight="bold", color=PRIMARY, pad=12)
ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
ax.grid(True, alpha=0.3, color="#dee2e6")
ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.05])
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig2_roc_curves.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# FIGURE 3 — PRECISION-RECALL CURVES
# =============================================================================

print("=" * 65)
print("  FIGURE 3 - Courbes Precision-Rappel")
print("=" * 65)

fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")
baseline = y_te.sum() / len(y_te)
ax.axhline(y=baseline, color="k", linestyle="--", alpha=0.4,
           label=f"Baseline (taux panne = {baseline:.4f})")

for (name, proba), c, s, lw in zip(probas.items(), pal, styles, lws):
    pr, rc, _ = precision_recall_curve(y_te, proba)
    ap = auc(rc, pr)
    ax.plot(rc, pr, color=c, lw=lw, linestyle=s,
            label=f"{name}  (AP = {ap:.4f})")

ax.set_xlabel("Recall (Taux de Detection)", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title(
    "Courbes Precision-Rappel - Comparaison des Modeles\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=12, fontweight="bold", color=PRIMARY, pad=12)
ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
ax.grid(True, alpha=0.3, color="#dee2e6")
ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.05])
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig3_pr_curves.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# FIGURE 4 — LEARNING CURVE
# =============================================================================

print("=" * 65)
print("  FIGURE 4 - Courbe d'apprentissage XGBoost")
print("=" * 65)

train_sizes = [5000, 15000, 40000, 80000, 130000, len(X_sm)]
train_aucs, test_aucs = [], []

np.random.seed(42)
for n in train_sizes:
    idx     = np.random.choice(len(X_sm), n, replace=False)
    Xs, ys  = X_sm[idx], y_sm[idx]
    m_lc    = xgb.XGBClassifier(
        n_estimators=100, max_depth=6, scale_pos_weight=sw,
        random_state=42, verbosity=0, eval_metric="logloss")
    m_lc.fit(Xs, ys)
    pt = m_lc.predict_proba(Xs)[:, 1]
    pp = m_lc.predict_proba(X_te)[:, 1]
    fpr_tr,tpr_tr,_ = roc_curve(ys, pt)
    fpr_te,tpr_te,_ = roc_curve(y_te, pp)
    train_aucs.append(auc(fpr_tr, tpr_tr))
    test_aucs.append(auc(fpr_te, tpr_te))
    print(f"    n={n:>7}: train_auc={train_aucs[-1]:.4f}  test_auc={test_aucs[-1]:.4f}")

fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")
ts_k = [t/1000 for t in train_sizes]

ax.plot(ts_k, train_aucs, "o-",  color=PRIMARY,  lw=2.5, ms=8,
        label="AUC Train (apres SMOTE)")
ax.plot(ts_k, test_aucs,  "s--", color=DANGER, lw=2.5, ms=8,
        label="AUC Test (donnees reelles)")
ax.fill_between(ts_k, train_aucs, test_aucs,
                alpha=0.08, color=PRIMARY, label="Ecart train/test")
ax.axhline(y=0.50, color="gray", linestyle=":", alpha=0.5,
           label="AUC aleatoire = 0.50")

ax.set_xlabel("Taille du jeu d'entrainement (milliers de lignes)", fontsize=12)
ax.set_ylabel("AUC-ROC", fontsize=12)
ax.set_title(
    "Courbe d'Apprentissage - XGBoost\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=12, fontweight="bold", color=PRIMARY, pad=12)
ax.legend(fontsize=11, framealpha=0.95)
ax.grid(True, alpha=0.3, color="#dee2e6")
ax.set_ylim([0.45, 1.02])
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig4_learning_curve.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# FIGURE 5 — SHAP IMPORTANCE
# =============================================================================

print("=" * 65)
print("  FIGURE 5 - Importance SHAP")
print("=" * 65)

shap_df = pd.read_csv(SHAP_CSV)
top     = shap_df.head(12).sort_values("mean_abs_shap")
colors  = [PRIMARY if i >= len(top)-3 else ACCENT for i in range(len(top))]

fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")

bars = ax.barh(top["feature"], top["mean_abs_shap"],
               color=colors, edgecolor="white", height=0.7)
for bar, val in zip(bars, top["mean_abs_shap"]):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9, color="#333")

legend_elements = [
    mpatches.Patch(facecolor=PRIMARY, label="Top 3 features"),
    mpatches.Patch(facecolor=ACCENT,  label="Autres features"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=10)
ax.set_xlabel("Valeur SHAP Moyenne |Absolue|", fontsize=12)
ax.set_title(
    "Importance des Features par Valeur SHAP - XGBoost\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=12, fontweight="bold", color=PRIMARY, pad=12)
ax.grid(True, axis="x", alpha=0.3, color="#dee2e6")
ax.set_axisbelow(True)
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig5_shap_importance.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# FIGURE 6 — THRESHOLD ANALYSIS
# =============================================================================

print("=" * 65)
print("  FIGURE 6 - Analyse du seuil de decision")
print("=" * 65)

thresholds  = np.arange(0.01, 0.61, 0.01)
recalls, precisions, f1s = [], [], []

for t in thresholds:
    yp = (p_xgb >= t).astype(int)
    recalls.append(recall_score(y_te, yp, zero_division=0))
    precisions.append(precision_score(y_te, yp, zero_division=0))
    f1s.append(f1_score(y_te, yp, zero_division=0))

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")

ax.plot(thresholds, recalls,    color=DANGER,   lw=2.5, label="Recall (taux detection pannes)")
ax.plot(thresholds, precisions, color=SUCCESS,  lw=2.5, label="Precision")
ax.plot(thresholds, f1s,        color=PRIMARY,  lw=2.0, linestyle="--", label="F1-Score")
ax.axvline(x=0.10, color=ORANGE, lw=2, linestyle=":", label="Seuil retenu = 0.10")
ax.axvline(x=0.50, color="gray", lw=1.5, linestyle=":", alpha=0.6,
           label="Seuil par defaut = 0.50")

# Recall value at operating threshold
recall_at_010 = recalls[9]
ax.annotate(
    f"Seuil retenu\nRecall={recall_at_010:.3f}",
    xy=(0.10, recall_at_010),
    xytext=(0.18, recall_at_010 + 0.05),
    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5),
    fontsize=10, color=ORANGE, fontweight="bold")

ax.set_xlabel("Seuil de Decision", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title(
    "Analyse du Seuil de Decision - XGBoost\n"
    "Sagemcom Tunisie  Maintenance Predictive Four CMS",
    fontsize=12, fontweight="bold", color=PRIMARY, pad=12)
ax.legend(fontsize=10, framealpha=0.95)
ax.grid(True, alpha=0.3, color="#dee2e6")
ax.set_xlim([0, 0.61]); ax.set_ylim([-0.02, 1.05])
plt.tight_layout()
path = os.path.join(FIG_DIR, "fig6_threshold_analysis.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  [SAUVEGARDE] {path}")
print()

# =============================================================================
# SUMMARY
# =============================================================================

print("=" * 65)
print("  JOUR 4 - FIGURES TERMINEES")
print("=" * 65)
print()
figs = [f for f in os.listdir(FIG_DIR) if f.endswith(".png")]
for f in sorted(figs):
    size_kb = os.path.getsize(os.path.join(FIG_DIR, f)) // 1024
    print(f"  [OK] {f:<45} {size_kb} KB")
print()
print("  Toutes les figures sont pretes pour le rapport LaTeX.")
print()
