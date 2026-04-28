"""
=============================================================================
Sagemcom Tunisie — PFE : Maintenance Prédictive Four CMS
=============================================================================
Script  : 01_preprocessing.py
Auteur  : Ferjani Moemen
Encadrant : JAZI Abdelhamid — Business Intelligence Engineer
Date    : Avril 2025

Objectif :
    Charger le dataset brut de maintenance prédictive, construire les features
    pertinentes, équilibrer les classes via SMOTE, et sauvegarder les jeux de
    données prêts pour la modélisation (Day 2).

Étapes :
    1. Chargement et audit initial
    2. Nettoyage (suppression doublons, colonnes inutiles)
    3. Feature engineering (rolling statistics, age machine, date features)
    4. Split stratifié train/test AVANT tout rééchantillonnage
    5. Application de SMOTE sur le train uniquement
    6. Sauvegarde des artefacts (CSV + rapport EDA)

Dépendances :
    pip install pandas numpy scikit-learn imbalanced-learn
=============================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION — adapter les chemins si nécessaire
# =============================================================================

RAW_DATA_PATH  = "predictive_maintenance_dataset.csv"
OUTPUT_DIR     = "ml_outputs"
RANDOM_STATE   = 42
TEST_SIZE      = 0.20
SMOTE_K        = 5       # k_neighbors pour SMOTE

# Métriques avec signal fort (identifiées par EDA — ratio failure/normal > 25x)
SIGNAL_METRICS = ["metric2", "metric4", "metric7"]

# Métriques à conserver telles quelles (signal faible mais non nul)
WEAK_METRICS   = ["metric1", "metric5", "metric9"]

# Métriques supprimées : metric3 (corrélation négligeable), metric6 (idem),
#                        metric8 (identique à metric7 — confirmé df.all())
DROP_METRICS   = ["metric3", "metric6", "metric8"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1. CHARGEMENT ET AUDIT INITIAL
# =============================================================================

print("=" * 65)
print("  ÉTAPE 1 — Chargement et audit du dataset brut")
print("=" * 65)

df = pd.read_csv(RAW_DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["device", "date"]).reset_index(drop=True)

n_rows, n_cols    = df.shape
n_devices         = df["device"].nunique()
n_failures        = df["failure"].sum()
failure_rate      = df["failure"].mean() * 100
date_min          = df["date"].min().date()
date_max          = df["date"].max().date()

print(f"  Lignes totales     : {n_rows:,}")
print(f"  Colonnes           : {n_cols}")
print(f"  Appareils uniques  : {n_devices:,}")
print(f"  Jours couverts     : {date_min} → {date_max}")
print(f"  Pannes (failure=1) : {n_failures}")
print(f"  Taux de panne      : {failure_rate:.4f} %")
print(f"  Valeurs nulles     : {df.isnull().sum().sum()}")
print()

# Vérification : metric7 == metric8 sur toutes les lignes
assert (df["metric7"] == df["metric8"]).all(), \
    "ALERTE : metric7 et metric8 diffèrent — vérifier le dataset."
print("  [OK] metric7 == metric8 confirmé → metric8 sera supprimée.")
print()

# Rapport sur les pannes par appareil
failures_per_device = df[df["failure"] == 1]["device"].value_counts()
print(f"  Appareils avec >= 1 panne : {len(failures_per_device)}")
print(f"  Max pannes par appareil   : {failures_per_device.max()}")
print()

# =============================================================================
# 2. NETTOYAGE
# =============================================================================

print("=" * 65)
print("  ÉTAPE 2 — Nettoyage")
print("=" * 65)

# Suppression des métriques inutiles
df = df.drop(columns=DROP_METRICS)
print(f"  Colonnes supprimées : {DROP_METRICS}")

# Aucune ligne dupliquée (même device + même date)
dupes = df.duplicated(subset=["device", "date"]).sum()
print(f"  Lignes dupliquées (device+date) : {dupes}")
print()

# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================

print("=" * 65)
print("  ÉTAPE 3 — Feature engineering")
print("=" * 65)

# --- 3a. Rolling statistics sur les métriques à fort signal ---
# IMPORTANT : shift(1) pour éviter le data leakage (on n'utilise pas le jour J)
# Fenêtres 3 jours et 7 jours capturent la dégradation progressive pré-panne
# (confirmé EDA : signal visible dès J-7 avant la panne)

for col in SIGNAL_METRICS:
    shifted = df.groupby("device")[col].transform(lambda x: x.shift(1))

    df[f"{col}_roll3_mean"] = shifted.groupby(df["device"]).transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    df[f"{col}_roll7_mean"] = shifted.groupby(df["device"]).transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df[f"{col}_roll7_max"] = shifted.groupby(df["device"]).transform(
        lambda x: x.rolling(7, min_periods=1).max()
    )

# Correction : recalcul propre avec groupby rolling
for col in SIGNAL_METRICS:
    df[f"{col}_roll3_mean"] = (
        df.groupby("device")[col]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    )
    df[f"{col}_roll7_mean"] = (
        df.groupby("device")[col]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    )
    df[f"{col}_roll7_max"] = (
        df.groupby("device")[col]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).max())
    )

print(f"  Rolling features créées (3j + 7j mean + 7j max) pour : {SIGNAL_METRICS}")

# --- 3b. Âge de l'appareil (jours depuis première observation) ---
# Capture l'usure cumulée — les pannes surviennent souvent sur des machines âgées
df["device_age_days"] = df.groupby("device").cumcount()
print("  Feature 'device_age_days' créée")

# --- 3c. Features temporelles ---
df["month"]      = df["date"].dt.month
df["dayofweek"]  = df["date"].dt.dayofweek
print("  Features temporelles créées : month, dayofweek")

# --- 3d. Suppression des colonnes non numériques ---
df = df.drop(columns=["date", "device"])
print("  Colonnes 'date' et 'device' supprimées")

# --- 3e. Gestion des NaN issus du rolling (premières lignes par appareil) ---
n_nan_before = df.isnull().sum().sum()
df = df.fillna(0)
print(f"  NaN remplis par 0 : {n_nan_before} valeurs concernées")

print()
print(f"  Dataset final : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
print(f"  Features      : {df.drop(columns=['failure']).columns.tolist()}")
print()

# =============================================================================
# 4. SPLIT STRATIFIÉ TRAIN / TEST
# =============================================================================

print("=" * 65)
print("  ÉTAPE 4 — Split stratifié train/test (80/20)")
print("=" * 65)

# RÈGLE CRITIQUE : le split se fait AVANT SMOTE pour éviter toute fuite
# entre données synthétiques et données de test réelles.

X = df.drop(columns=["failure"])
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

print(f"  Train : {X_train.shape[0]:,} lignes | Pannes : {y_train.sum()} ({y_train.mean()*100:.3f} %)")
print(f"  Test  : {X_test.shape[0]:,} lignes | Pannes : {y_test.sum()} ({y_test.mean()*100:.3f} %)")
print()

# =============================================================================
# 5. SMOTE — RÉÉCHANTILLONNAGE SUR LE TRAIN UNIQUEMENT
# =============================================================================

print("=" * 65)
print("  ÉTAPE 5 — Application de SMOTE (train uniquement)")
print("=" * 65)

# SMOTE : génère des échantillons synthétiques de la classe minoritaire
# en interpolant entre les k voisins les plus proches.
# k_neighbors=5 est la valeur par défaut — raisonnable avec 85 échantillons positifs.

smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_K)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"  Avant SMOTE : {y_train.value_counts()[0]:,} négatifs / {y_train.sum()} positifs")
print(f"  Après SMOTE : {pd.Series(y_train_sm).value_counts()[0]:,} négatifs / {pd.Series(y_train_sm).value_counts()[1]:,} positifs")
print(f"  Taux de panne après SMOTE : 50.00 % (équilibré)")
print(f"  Taille train finale : {X_train_sm.shape[0]:,} lignes × {X_train_sm.shape[1]} features")
print()

# =============================================================================
# 6. SAUVEGARDE DES ARTEFACTS
# =============================================================================

print("=" * 65)
print("  ÉTAPE 6 — Sauvegarde des artefacts")
print("=" * 65)

# Train SMOTE
train_sm = pd.DataFrame(X_train_sm, columns=X.columns)
train_sm["failure"] = y_train_sm.values
train_sm.to_csv(os.path.join(OUTPUT_DIR, "train_smote.csv"), index=False)
print(f"  [SAUVEGARDÉ] {OUTPUT_DIR}/train_smote.csv  ({len(train_sm):,} lignes)")

# Test (jamais touché par SMOTE)
test_df = pd.DataFrame(X_test, columns=X.columns)
test_df["failure"] = y_test.values
test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
print(f"  [SAUVEGARDÉ] {OUTPUT_DIR}/test.csv         ({len(test_df):,} lignes)")

# Feature names (utiles pour Day 2 et export ONNX)
feature_names = list(X.columns)
with open(os.path.join(OUTPUT_DIR, "feature_names.txt"), "w") as f:
    for feat in feature_names:
        f.write(feat + "\n")
print(f"  [SAUVEGARDÉ] {OUTPUT_DIR}/feature_names.txt ({len(feature_names)} features)")

# Rapport EDA texte (pour le rapport PFE)
eda_report = f"""
=============================================================================
RAPPORT EDA — Maintenance Prédictive Four CMS — Sagemcom Tunisie
=============================================================================

DATASET BRUT
  Fichier         : {RAW_DATA_PATH}
  Période         : {date_min} → {date_max}
  Lignes totales  : {n_rows:,}
  Colonnes        : {n_cols}
  Appareils       : {n_devices:,}
  Pannes          : {n_failures} (taux = {failure_rate:.4f} %)
  Valeurs nulles  : 0

OBSERVATIONS CLÉS
  • Déséquilibre extrême : 1 panne pour ~1174 observations normales
  • Chaque appareil ne subit qu'une seule panne sur la période (max = 1)
  • metric7 == metric8 sur 100 % des lignes → metric8 supprimée (redondante)
  • metric3 et metric6 : corrélation avec failure ≈ 0 → supprimées
  • metric2, metric4, metric7 : signal fort (ratio moyen 26x, 32x, 115x
    sur les jours de panne vs jours normaux)
  • Signal détectable dès J-7 avant la panne (dégradation progressive)

FEATURES FINALES ({len(feature_names)} au total)
  Brutes conservées : metric1, metric2, metric4, metric5, metric7, metric9
  Rolling (3j mean) : metric2_roll3_mean, metric4_roll3_mean, metric7_roll3_mean
  Rolling (7j mean) : metric2_roll7_mean, metric4_roll7_mean, metric7_roll7_mean
  Rolling (7j max)  : metric2_roll7_max,  metric4_roll7_max,  metric7_roll7_max
  Temporelles       : month, dayofweek
  Machine           : device_age_days

SPLIT TRAIN/TEST
  Stratification sur 'failure' (ratio préservé dans chaque partition)
  Train brut : {X_train.shape[0]:,} lignes ({y_train.sum()} pannes)
  Test       : {X_test.shape[0]:,} lignes ({y_test.sum()} pannes)

APRÈS SMOTE (train uniquement)
  Train équilibré : {X_train_sm.shape[0]:,} lignes (50 % / 50 %)
  Méthode         : SMOTE k_neighbors={SMOTE_K}, random_state={RANDOM_STATE}
=============================================================================
"""

with open(os.path.join(OUTPUT_DIR, "eda_report.txt"), "w", encoding="utf-8") as f:
    f.write(eda_report)
print(f"  [SAUVEGARDÉ] {OUTPUT_DIR}/eda_report.txt")

print()
print("=" * 65)
print("  JOUR 1 TERMINÉ — Prêt pour 02_modeling.py")
print("=" * 65)
print(eda_report)