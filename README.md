# Maintenance Predictive Four CMS — Sagemcom Tunisie
## PFE 2025 | Ferjani Moemen | Encadrant : JAZI Abdelhamid

---

## Description

Systeme de maintenance predictive pour le four CMS de la ligne SMT.
Le modele predit la probabilite de panne d'un appareil a partir de
9 metriques capteur journalieres, avec export ONNX et interface Streamlit.

---

## Structure du projet

```
Four/
├── predictive_maintenance_dataset.csv   <- Dataset brut (124 494 lignes)
├── 01_preprocessing.py                  <- Feature engineering + SMOTE
├── 02_modeling.py                       <- Entrainement + selection modele
├── 03_export_mlflow.py                  <- Export ONNX + MLflow tracking
├── 04_figures.py                        <- Figures academiques pour rapport
├── app.py                               <- Interface Streamlit
├── requirements.txt                     <- Dependances Python
├── README.md                            <- Ce fichier
└── ml_outputs/
    ├── train_smote.csv                  <- Genere par 01_preprocessing.py
    ├── test.csv                         <- Genere par 01_preprocessing.py
    ├── feature_names.txt                <- Liste des 18 features
    ├── xgboost_final.json               <- Modele sklearn
    ├── model.onnx                       <- Modele ONNX (inference)
    ├── feature_mapping.json             <- Mapping f0->metric1, f1->metric2...
    ├── final_metrics.json               <- Metriques finales
    ├── shap_importance.csv              <- Importance SHAP
    ├── model_comparison.csv             <- Comparaison 4 modeles
    ├── device_history.json              <- Historique mesures (genere par app)
    ├── mlruns/                          <- MLflow tracking
    └── figures/                         <- Figures PNG pour rapport
        ├── fig1_correlation_matrix.png
        ├── fig2_roc_curves.png
        ├── fig3_pr_curves.png
        ├── fig4_learning_curve.png
        ├── fig5_shap_importance.png
        └── fig6_threshold_analysis.png
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Execution (ordre obligatoire)

### Etape 1 — Preprocessing et feature engineering
```bash
python 01_preprocessing.py
```
Produit : `ml_outputs/train_smote.csv`, `ml_outputs/test.csv`

### Etape 2 — Entrainement et selection du modele
```bash
python 02_modeling.py
```
Produit : `ml_outputs/xgboost_final.json`, `ml_outputs/final_metrics.json`,
          `ml_outputs/shap_importance.csv`, `ml_outputs/model_comparison.csv`

### Etape 3 — Export ONNX et MLflow
```bash
python 03_export_mlflow.py
```
Produit : `ml_outputs/model.onnx`, `ml_outputs/feature_mapping.json`,
          `ml_outputs/mlruns/`

### Etape 4 — Figures pour le rapport
```bash
python 04_figures.py
```
Produit : `ml_outputs/figures/fig1_*.png` a `fig6_*.png`

### Etape 5 — Lancer l'application Streamlit
```bash
streamlit run app.py
# ou sur Windows si streamlit n'est pas reconnu :
python -m streamlit run app.py
```

---

## Utilisation de l'application

1. Ouvrir `http://localhost:8501` dans le navigateur
2. **Onglet Prediction** : saisir les 9 metriques brutes du capteur
   - L'app calcule automatiquement les 18 features du modele
   - Cliquer "Enregistrer dans l'historique" apres chaque mesure
     pour ameliorer les rolling features au fil des jours
3. **Onglet Retrain Pipeline** : uploader un nouveau CSV pour relancer
   le pipeline complet et potentiellement changer de modele
4. **MLflow UI** : visualiser tous les runs
   ```bash
   mlflow ui --backend-store-uri ml_outputs/mlruns --port 5000
   ```

---

## Architecture ML

| Etape | Detail |
|---|---|
| Dataset | 124 494 lignes, 1 169 appareils, 106 pannes (0.085%) |
| Features | 18 (6 brutes + 9 rolling stats + 3 derivees) |
| Desequilibre | SMOTE k=5 -> 199 020 lignes equilibrees (50/50) |
| Modeles | Logistic Regression, Random Forest, XGBoost, LightGBM |
| Selection | Meilleur AUC-ROC sur jeu de test reel |
| Modele retenu | XGBoost (AUC-ROC = 0.8962) |
| Seuil decision | 0.10 (optimise pour maximiser le Recall) |
| Recall final | 0.619 (13/21 pannes detectees) |
| Export | ONNX (parity diff < 1e-7) |
| Tracking | MLflow (experience : sagemcom_predictive_maintenance) |

---

## Format du dataset (pour Retrain avec nouvelles donnees)

Le CSV doit contenir exactement ces colonnes :

```
date, device, failure, metric1, metric2, metric3, metric4,
metric5, metric6, metric7, metric8, metric9
```

- `date` : format YYYY-MM-DD
- `device` : identifiant unique de l'appareil (string)
- `failure` : 0 ou 1 (binaire)
- `metric1` a `metric9` : valeurs numeriques

---

## Encadrants et contexte

- **Etudiant** : Ferjani Moemen
- **Encadrant entreprise** : JAZI Abdelhamid (Business Intelligence Engineer, Sagemcom)
- **Encadrant academique** : M. Anis Jdidi (University of Sfax)
- **Entreprise** : Sagemcom Tunisie — fabrication de cartes electroniques
- **Annee** : 2025
