"""
=============================================================================
Sagemcom Tunisie — PFE : Maintenance Prédictive Four CMS
=============================================================================
Application : app.py  (Streamlit)
Auteur      : Ferjani Moemen
Encadrant   : JAZI Abdelhamid — Business Intelligence Engineer
Date        : Avril 2025

Lancement :
    streamlit run app.py

Description :
    Interface web permettant à un technicien de saisir les paramètres
    du four CMS et d'obtenir en temps réel :
      - La probabilité de panne (score 0–100 %)
      - Une jauge de risque visuelle (Faible / Modéré / Élevé / Critique)
      - Un tableau SHAP indiquant quelles métriques contribuent le plus
      - L'historique des prédictions de la session

Dépendances :
    pip install streamlit plotly pandas numpy onnxruntime
=============================================================================
"""

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import onnxruntime as rt

# =============================================================================
# CONFIGURATION PAGE
# =============================================================================

st.set_page_config(
    page_title="Maintenance Prédictive — Sagemcom",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# STYLE CSS PERSONNALISÉ
# =============================================================================

st.markdown("""
<style>
    /* Header principal */
    .main-header {
        background: linear-gradient(90deg, #002B5C 0%, #1F3864 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #B8C9E1; margin: 0.3rem 0 0; font-size: 0.95rem; }

    /* Cartes métriques */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 5px solid #002B5C;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }

    /* Alertes risque */
    .risk-low      { background:#d4edda; border-left:5px solid #28a745;
                     padding:1rem; border-radius:8px; }
    .risk-moderate { background:#fff3cd; border-left:5px solid #ffc107;
                     padding:1rem; border-radius:8px; }
    .risk-high     { background:#f8d7da; border-left:5px solid #dc3545;
                     padding:1rem; border-radius:8px; }
    .risk-critical { background:#721c24; border-left:5px solid #491217;
                     padding:1rem; border-radius:8px; color:white; }

    /* Sidebar */
    .sidebar-section {
        background: #f0f4f8;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #6c757d;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CHARGEMENT DU MODÈLE ET DE LA CONFIG
# =============================================================================

@st.cache_resource
def load_model():
    """Charge le modèle ONNX une seule fois au démarrage."""
    sess = rt.InferenceSession("ml_outputs/model.onnx")
    return sess

@st.cache_data
def load_config():
    """Charge le mapping features et les métriques finales."""
    with open("ml_outputs/feature_mapping.json") as f:
        mapping = json.load(f)
    with open("ml_outputs/final_metrics.json") as f:
        metrics = json.load(f)
    shap_df = pd.read_csv("ml_outputs/shap_importance.csv")
    return mapping, metrics, shap_df

try:
    sess               = load_model()
    mapping, metrics, shap_df = load_config()
    feature_names      = mapping["feature_names"]
    THRESHOLD          = mapping["threshold"]
    MODEL_LOADED       = True
except Exception as e:
    MODEL_LOADED = False
    st.error(f"❌ Erreur chargement modèle : {e}")
    st.stop()

# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def predict_proba(values: list) -> float:
    """Exécute l'inférence ONNX et retourne la probabilité de panne."""
    x = np.array(values, dtype=np.float32).reshape(1, -1)
    input_name = sess.get_inputs()[0].name
    outputs    = sess.run(None, {input_name: x})
    prob_failure = float(outputs[1][0][1])
    return prob_failure

def get_risk_level(prob: float) -> dict:
    """Détermine le niveau de risque à partir de la probabilité."""
    if prob < 0.10:
        return {"level": "Faible",    "color": "#28a745", "icon": "✅",
                "css": "risk-low",
                "msg": "Fonctionnement normal. Aucune action requise."}
    elif prob < 0.30:
        return {"level": "Modéré",    "color": "#ffc107", "icon": "⚠️",
                "css": "risk-moderate",
                "msg": "Légère déviation détectée. Surveillance recommandée."}
    elif prob < 0.60:
        return {"level": "Élevé",     "color": "#dc3545", "icon": "🔴",
                "css": "risk-high",
                "msg": "Risque significatif. Inspection préventive conseillée."}
    else:
        return {"level": "Critique",  "color": "#491217", "icon": "🚨",
                "css": "risk-critical",
                "msg": "ALERTE : Panne imminente probable. Intervention immédiate."}

def make_gauge(prob: float, risk: dict) -> go.Figure:
    """Crée la jauge de probabilité de panne."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        number={"suffix": " %", "font": {"size": 36, "color": risk["color"]}},
        delta={"reference": THRESHOLD * 100, "increasing": {"color": "#dc3545"},
               "decreasing": {"color": "#28a745"},
               "suffix": "% vs seuil"},
        gauge={
            "axis":  {"range": [0, 100], "tickwidth": 1, "tickcolor": "#444"},
            "bar":   {"color": risk["color"], "thickness": 0.3},
            "steps": [
                {"range": [0, 10],  "color": "#d4edda"},
                {"range": [10, 30], "color": "#fff3cd"},
                {"range": [30, 60], "color": "#f8d7da"},
                {"range": [60, 100],"color": "#f5c6cb"},
            ],
            "threshold": {
                "line":  {"color": "#002B5C", "width": 3},
                "thickness": 0.8,
                "value": THRESHOLD * 100,
            },
        },
        title={"text": f"Probabilité de panne<br><span style='font-size:14px;"
                       f"color:{risk['color']}'>{risk['icon']} Risque {risk['level']}</span>",
               "font": {"size": 18}},
    ))
    fig.update_layout(
        height=300, margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Arial")
    )
    return fig

def make_shap_bar(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Crée le graphique d'importance SHAP."""
    top = shap_df.head(top_n).sort_values("mean_abs_shap")
    colors = ["#002B5C" if i >= len(top) - 3 else "#4A90D9"
              for i in range(len(top))]
    fig = go.Figure(go.Bar(
        x=top["mean_abs_shap"], y=top["feature"],
        orientation="h", marker_color=colors,
        text=[f"{v:.3f}" for v in top["mean_abs_shap"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="Importance SHAP des features (Top 10)",
        xaxis_title="Valeur SHAP moyenne |absolue|",
        yaxis_title="",
        height=380,
        margin=dict(l=160, r=60, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", size=13),
        xaxis=dict(showgrid=True, gridcolor="#eee"),
    )
    return fig

# =============================================================================
# INITIALISATION SESSION STATE
# =============================================================================

if "history" not in st.session_state:
    st.session_state.history = []

# =============================================================================
# HEADER
# =============================================================================

st.markdown("""
<div class="main-header">
    <h1>🔧 Maintenance Prédictive — Four CMS</h1>
    <p>Sagemcom Tunisie · PFE 2025 · Modèle XGBoost ONNX · Seuil de décision : 10 %</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR — SAISIE DES PARAMÈTRES
# =============================================================================

with st.sidebar:
    st.markdown("## 📋 Paramètres du four CMS")
    st.markdown("*Saisir les valeurs mesurées pour la journée courante.*")
    st.divider()

    # Métriques brutes — valeurs par défaut = moyennes dataset normal
    st.markdown("### 📊 Métriques brutes")

    metric1 = st.number_input("metric1",  min_value=0,
        value=122_000_000, step=1_000_000,
        help="Compteur opérationnel principal (range : 0 – 244M)")
    metric2 = st.number_input("metric2",  min_value=0,
        value=0, step=10,
        help="Signal fort pré-panne (normal ≈ 0–50, critique > 2000)")
    metric4 = st.number_input("metric4",  min_value=0,
        value=0, step=1,
        help="Signal fort pré-panne (normal ≈ 0–5, critique > 30)")
    metric5 = st.number_input("metric5",  min_value=1,
        value=10, step=1,
        help="Métrique modérée (range habituel : 1–98)")
    metric7 = st.number_input("metric7",  min_value=0,
        value=0, step=1,
        help="Signal fort pré-panne (normal ≈ 0, critique > 10)")
    metric9 = st.number_input("metric9",  min_value=0,
        value=0, step=1,
        help="Métrique secondaire (range : 0–70000)")

    st.divider()
    st.markdown("### 📅 Features temporelles & machine")

    device_age = st.number_input("Ancienneté appareil (jours)",
        min_value=0, value=100, step=1,
        help="Nombre de jours depuis la première observation de cet appareil")
    month      = st.slider("Mois",  1, 12, 6)
    dayofweek  = st.slider("Jour de la semaine (0=Lundi, 6=Dimanche)", 0, 6, 1)

    st.divider()
    st.markdown("### 📈 Moyennes glissantes (J-3 et J-7)")
    st.caption("Saisir les moyennes des 3 et 7 derniers jours pour metric2, metric4, metric7.")

    m2_r3  = st.number_input("metric2 — moy. 3j",  0, value=0, step=1)
    m2_r7  = st.number_input("metric2 — moy. 7j",  0, value=0, step=1)
    m2_max7= st.number_input("metric2 — max  7j",  0, value=0, step=1)
    m4_r3  = st.number_input("metric4 — moy. 3j",  0, value=0, step=1)
    m4_r7  = st.number_input("metric4 — moy. 7j",  0, value=0, step=1)
    m4_max7= st.number_input("metric4 — max  7j",  0, value=0, step=1)
    m7_r3  = st.number_input("metric7 — moy. 3j",  0, value=0, step=1)
    m7_r7  = st.number_input("metric7 — moy. 7j",  0, value=0, step=1)
    m7_max7= st.number_input("metric7 — max  7j",  0, value=0, step=1)

    st.divider()
    predict_btn = st.button("🔍 Lancer la prédiction", use_container_width=True,
                            type="primary")

# =============================================================================
# CORPS PRINCIPAL — ONGLETS
# =============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Prédiction", "📊 Importance des features",
    "📋 Historique session", "📈 Performance modèle"
])

# ─── TAB 1 : PRÉDICTION ────────────────────────────────────────────────────

with tab1:
    if predict_btn:
        # Construire le vecteur de features dans le bon ordre
        feature_values = [
            metric1, metric2, metric4, metric5, metric7, metric9,
            m2_r3,  m2_r7,  m2_max7,
            m4_r3,  m4_r7,  m4_max7,
            m7_r3,  m7_r7,  m7_max7,
            device_age, month, dayofweek
        ]

        prob = predict_proba(feature_values)
        risk = get_risk_level(prob)

        # Jauge + niveau de risque
        col_gauge, col_info = st.columns([1, 1])

        with col_gauge:
            st.plotly_chart(make_gauge(prob, risk), use_container_width=True)

        with col_info:
            st.markdown(f"""
            <div class="{risk['css']}">
                <h3>{risk['icon']} Niveau de risque : {risk['level']}</h3>
                <p style="margin:0.5rem 0 0">{risk['msg']}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            col_a, col_b = st.columns(2)
            col_a.metric("Probabilité de panne", f"{prob*100:.2f} %")
            col_b.metric("Seuil de décision",    f"{THRESHOLD*100:.0f} %")
            col_a.metric("Décision", "⚠️ ALERTE" if prob >= THRESHOLD else "✅ Normal")
            col_b.metric("Pannes détectées (test)", "13 / 21 (61.9 %)")

        # Contribuiton des features importantes à cette prédiction
        st.divider()
        st.markdown("#### 🔍 Métriques critiques pour cette prédiction")

        feat_display = pd.DataFrame({
            "Feature":        feature_names,
            "Valeur saisie":  feature_values,
            "Importance SHAP": shap_df.set_index("feature")
                                      .reindex(feature_names)["mean_abs_shap"]
                                      .values
        }).sort_values("Importance SHAP", ascending=False).head(8)

        st.dataframe(feat_display.style.format({
            "Valeur saisie":   "{:.0f}",
            "Importance SHAP": "{:.4f}"
        }).background_gradient(subset=["Importance SHAP"], cmap="Blues"),
        use_container_width=True, hide_index=True)

        # Ajouter à l'historique
        st.session_state.history.append({
            "metric2": metric2, "metric4": metric4, "metric7": metric7,
            "device_age_days": device_age,
            "Prob (%)": round(prob * 100, 2),
            "Risque": risk["level"],
            "Décision": "ALERTE" if prob >= THRESHOLD else "Normal",
        })

    else:
        st.info("👈 Renseignez les paramètres dans la barre latérale et cliquez sur "
                "**Lancer la prédiction**.")

        # Affichage exemple avec valeurs normales
        st.markdown("#### Exemple — Appareil en bonne santé")
        example_normal = predict_proba([122_000_000, 0, 0, 10, 0, 0,
                                        0, 0, 0, 0, 0, 0, 0, 0, 0, 100, 6, 1])
        risk_ex = get_risk_level(example_normal)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(make_gauge(example_normal, risk_ex),
                            use_container_width=True)
        with col2:
            st.markdown(f"""
            <div class="{risk_ex['css']}">
                <h3>{risk_ex['icon']} Niveau : {risk_ex['level']}</h3>
                <p>{risk_ex['msg']}</p>
            </div>
            """, unsafe_allow_html=True)

# ─── TAB 2 : IMPORTANCE SHAP ───────────────────────────────────────────────

with tab2:
    st.markdown("### Importance globale des features (SHAP)")
    st.caption("Les valeurs SHAP mesurent la contribution moyenne de chaque "
               "feature aux prédictions du modèle sur le jeu de test complet.")

    col_chart, col_table = st.columns([3, 2])
    with col_chart:
        st.plotly_chart(make_shap_bar(shap_df), use_container_width=True)
    with col_table:
        st.markdown("#### Tableau complet")
        st.dataframe(
            shap_df[["rank", "feature", "mean_abs_shap"]].style.format(
                {"mean_abs_shap": "{:.4f}"}
            ).background_gradient(subset=["mean_abs_shap"], cmap="Blues"),
            use_container_width=True, hide_index=True, height=400
        )

    st.divider()
    st.markdown("""
    **Interprétation des top features :**
    - **metric1** — Compteur opérationnel principal. Sa valeur absolue
      influence fortement le score de risque global.
    - **device_age_days** — L'ancienneté de l'appareil capture l'usure
      cumulée. Les machines âgées ont un risque structurellement plus élevé.
    - **dayofweek / month** — Des effets de saisonnalité et de cycle de
      maintenance hebdomadaire sont capturés par le modèle.
    - **metric4_roll7_max** — Le pic maximal de metric4 sur 7 jours est le
      meilleur signal de dégradation progressive pré-panne.
    - **metric2, metric4, metric7** — Ces trois métriques présentent un ratio
      de 26×, 32× et 115× entre jours de panne et jours normaux.
    """)

# ─── TAB 3 : HISTORIQUE ────────────────────────────────────────────────────

with tab3:
    st.markdown("### Historique des prédictions — session courante")

    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)

        # KPIs rapides
        n_alerts = sum(1 for r in st.session_state.history if r["Décision"] == "ALERTE")
        col1, col2, col3 = st.columns(3)
        col1.metric("Prédictions effectuées", len(hist_df))
        col2.metric("Alertes déclenchées",    n_alerts,
                    delta=f"{n_alerts/len(hist_df)*100:.0f} %")
        col3.metric("Prob. moy. de panne",
                    f"{hist_df['Prob (%)'].mean():.2f} %")

        # Graphique évolution
        fig_hist = px.line(
            hist_df.reset_index(), x="index", y="Prob (%)",
            color_discrete_sequence=["#002B5C"],
            title="Évolution de la probabilité de panne",
            labels={"index": "Prédiction N°", "Prob (%)": "Probabilité (%)"}
        )
        fig_hist.add_hline(y=THRESHOLD * 100, line_dash="dash",
                           line_color="#dc3545",
                           annotation_text=f"Seuil {THRESHOLD*100:.0f}%")
        fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, use_container_width=True)

        # Tableau
        st.dataframe(hist_df.style.apply(
            lambda row: ["background-color: #f8d7da" if row["Décision"] == "ALERTE"
                         else "background-color: #d4edda"] * len(row), axis=1
        ), use_container_width=True, hide_index=True)

        if st.button("🗑️ Effacer l'historique"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Aucune prédiction effectuée dans cette session.")

# ─── TAB 4 : PERFORMANCE MODÈLE ────────────────────────────────────────────

with tab4:
    st.markdown("### Performance du modèle XGBoost — Jeu de test réel")
    st.caption(f"Test : 24 899 observations | 21 pannes réelles | "
               f"Seuil de décision : {THRESHOLD}")

    # Métriques clés
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUC-ROC",  f"{metrics.get('auc_roc', 0.895):.4f}",
                help="Capacité de discrimination — 1.0 = parfait")
    col2.metric("Recall",   f"{metrics.get('recall', 0.619):.4f}",
                help="Part des vraies pannes détectées")
    col3.metric("Precision",f"{metrics.get('precision', 0.012):.4f}",
                help="Part des alertes qui sont de vraies pannes")
    col4.metric("Avg Precision", f"{metrics.get('average_precision', 0.101):.4f}",
                help="AUC de la courbe Précision-Rappel")

    st.divider()

    # Matrice de confusion visuelle
    col_cm, col_comp = st.columns([1, 1])

    with col_cm:
        st.markdown("#### Matrice de confusion")
        tp = metrics.get("tp", 13)
        fp = metrics.get("fp", 1041)
        fn = metrics.get("fn", 8)
        tn = metrics.get("tn", 23837)

        cm_fig = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Prédit : Normal", "Prédit : Panne"],
            y=["Réel : Normal", "Réel : Panne"],
            colorscale=[[0, "#d4edda"], [0.5, "#fff3cd"], [1, "#dc3545"]],
            text=[[f"TN\n{tn:,}", f"FP\n{fp:,}"],
                  [f"FN\n{fn}", f"TP\n{tp}"]],
            texttemplate="%{text}",
            textfont={"size": 16, "color": "black"},
            showscale=False,
        ))
        cm_fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20),
                             paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(cm_fig, use_container_width=True)

    with col_comp:
        st.markdown("#### Comparaison des modèles")
        try:
            comp_df = pd.read_csv("ml_outputs/model_comparison.csv")
            st.dataframe(
                comp_df[["Modèle", "AUC-ROC", "Recall", "Precision", "TP", "FN"]]
                .style.highlight_max(subset=["AUC-ROC", "Recall"], color="#d4edda")
                .format({"AUC-ROC": "{:.4f}", "Recall": "{:.4f}",
                         "Precision": "{:.4f}"}),
                use_container_width=True, hide_index=True, height=200
            )
        except Exception:
            st.warning("model_comparison.csv non trouvé.")

    st.divider()
    st.markdown("""
    **Analyse du seuil de décision :**

    Le seuil de **10 %** a été retenu car en contexte industriel, le coût d'une
    panne non détectée (arrêt non planifié, perte de production, réparations
    urgentes) est bien supérieur au coût d'une fausse alarme (inspection
    préventive inutile). Ce compromis permet de détecter **13 pannes sur 21**
    avec 1 072 alertes préventives sur 24 899 observations.

    | Métrique | Valeur | Interprétation |
    |---|---|---|
    | AUC-ROC = 0.895 | Excellent | Le modèle classe correctement 89.5% des paires (panne, normal) |
    | Recall = 61.9% | Acceptable | 13/21 pannes détectées avant qu'elles surviennent |
    | Taux de non-détection | 38.1% | 8 pannes manquées — axe d'amélioration futur |
    """)

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("""
<div class="footer">
    Sagemcom Tunisie · PFE 2025 · Ferjani Moemen ·
    Modèle : XGBoost ONNX (AUC-ROC = 0.895) ·
    Encadrant : JAZI Abdelhamid
</div>
""", unsafe_allow_html=True)
