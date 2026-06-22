"""FraudSenseAI Streamlit Dashboard

Pages:
  - Dataset Overview
  - Fraud Analytics
  - Model Performance
  - Live Fraud Prediction
  - Risk Score Dashboard
  - LSTM vs RF Comparison
"""

import os, sys, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

st.set_page_config(
    page_title="FraudSenseAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        from ml.rf_model import RandomForestFraudDetector
        from ml.preprocessor import FraudPreprocessor
        rf = RandomForestFraudDetector()
        rf.load("outputs/rf_model.pkl")
        pre = FraudPreprocessor()
        pre.load_scaler("outputs/scaler.pkl")
        return rf, pre, True
    except Exception as e:
        return None, None, str(e)


@st.cache_data
def load_meta():
    path = "outputs/model_meta.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_predictions():
    path = "outputs/fraud_predictions.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_dataset_sample():
    for p in ["data/creditcard.csv", "data/synthetic_fraud.csv"]:
        if os.path.exists(p):
            return pd.read_csv(p, nrows=5000)
    return pd.DataFrame()


rf, pre, models_ok = load_models()
meta = load_meta()
pred_df = load_predictions()
df_sample = load_dataset_sample()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/FraudSenseAI-v1.0-blue", width=200)
    st.title("FraudSenseAI")
    st.caption("Intelligent Financial Fraud Detection")
    st.divider()
    page = st.radio("Navigate", [
        "🏠 Dataset Overview",
        "📊 Fraud Analytics",
        "🤖 Model Performance",
        "🔍 Live Prediction",
        "⚠️ Risk Dashboard",
        "📈 Model Comparison",
    ])
    st.divider()
    if models_ok is True:
        st.success("Models Loaded")
    else:
        st.warning("Run training/train.py first")

# ── Helper colors ──────────────────────────────────────────────────────────────
COLORS = {"Legit": "#2196F3", "Fraud": "#F44336",
          "Low": "#4CAF50", "Medium": "#FFC107", "High": "#F44336"}


# ── Page 1: Dataset Overview ──────────────────────────────────────────────────
if page == "🏠 Dataset Overview":
    st.title("Dataset Overview")
    st.caption("Credit Card Fraud Detection Dataset")

    if df_sample.empty:
        st.warning("No dataset found. Run training/train.py to generate synthetic data.")
    else:
        stats = meta.get("dataset_stats", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{stats.get('shape', [0])[0]:,}")
        c2.metric("Fraud Cases",        f"{stats.get('n_fraud', 0):,}")
        c3.metric("Legit Cases",        f"{stats.get('n_legit', 0):,}")
        c4.metric("Fraud Rate",         f"{stats.get('fraud_rate', 0):.4%}")

        st.subheader("Dataset Preview")
        st.dataframe(df_sample.head(10), use_container_width=True)

        st.subheader("Feature Statistics")
        v_cols = [c for c in df_sample.columns if c.startswith("V")][:10]
        st.dataframe(df_sample[v_cols + ["Amount"]].describe().round(3),
                     use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Class Distribution")
            counts = df_sample["Class"].value_counts().rename({0: "Legit", 1: "Fraud"})
            fig = px.bar(x=counts.index, y=counts.values,
                         color=counts.index,
                         color_discrete_map={"Legit": COLORS["Legit"],
                                             "Fraud": COLORS["Fraud"]},
                         labels={"x": "Class", "y": "Count"})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Amount Distribution by Class")
            fig = px.histogram(df_sample, x="Amount", color=df_sample["Class"].map(
                {0: "Legit", 1: "Fraud"}), nbins=60, barmode="overlay",
                color_discrete_map=COLORS, log_y=True,
                labels={"color": "Class"})
            st.plotly_chart(fig, use_container_width=True)


# ── Page 2: Fraud Analytics ───────────────────────────────────────────────────
elif page == "📊 Fraud Analytics":
    st.title("Fraud Analytics")

    if df_sample.empty:
        st.warning("No dataset found.")
    else:
        fraud_df = df_sample[df_sample["Class"] == 1]
        legit_df = df_sample[df_sample["Class"] == 0]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Pie Chart: Class Ratio")
            counts = df_sample["Class"].value_counts().rename({0: "Legit", 1: "Fraud"})
            fig = px.pie(values=counts.values, names=counts.index,
                         color=counts.index,
                         color_discrete_map=COLORS)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Transaction Amount: Fraud vs Legit")
            fig = go.Figure()
            fig.add_trace(go.Box(y=legit_df["Amount"].clip(0, 5000),
                                 name="Legit", marker_color=COLORS["Legit"]))
            fig.add_trace(go.Box(y=fraud_df["Amount"].clip(0, 5000),
                                 name="Fraud", marker_color=COLORS["Fraud"]))
            fig.update_layout(yaxis_title="Amount")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("V1 vs V2: Feature Scatter (Fraud highlighted)")
        sample = df_sample.sample(min(500, len(df_sample)), random_state=42)
        fig = px.scatter(sample, x="V1", y="V2",
                         color=sample["Class"].map({0: "Legit", 1: "Fraud"}),
                         color_discrete_map=COLORS, opacity=0.6,
                         labels={"color": "Class"})
        st.plotly_chart(fig, use_container_width=True)


# ── Page 3: Model Performance ─────────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.title("Model Performance")

    lstm_m = meta.get("lstm_metrics", {})
    rf_m   = meta.get("rf_metrics", {})

    if not lstm_m:
        st.warning("No metrics found. Run training/train.py first.")
    else:
        st.subheader("LSTM Model")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy",  f"{lstm_m.get('accuracy',0):.4f}")
        c2.metric("Precision", f"{lstm_m.get('precision',0):.4f}")
        c3.metric("Recall",    f"{lstm_m.get('recall',0):.4f}")
        c4.metric("F1 Score",  f"{lstm_m.get('f1',0):.4f}")
        c5.metric("ROC-AUC",   f"{lstm_m.get('roc_auc',0):.4f}")

        st.subheader("Random Forest Model")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy",  f"{rf_m.get('accuracy',0):.4f}")
        c2.metric("Precision", f"{rf_m.get('precision',0):.4f}")
        c3.metric("Recall",    f"{rf_m.get('recall',0):.4f}")
        c4.metric("F1 Score",  f"{rf_m.get('f1',0):.4f}")
        c5.metric("ROC-AUC",   f"{rf_m.get('roc_auc',0):.4f}")

        # Confusion matrices from saved PNGs
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("LSTM Confusion Matrix")
            p = "outputs/plots/03_lstm_confusion_matrix.png"
            if os.path.exists(p):
                st.image(p, use_column_width=True)

        with col2:
            st.subheader("RF Confusion Matrix")
            p = "outputs/plots/04_rf_confusion_matrix.png"
            if os.path.exists(p):
                st.image(p, use_column_width=True)

        st.subheader("ROC-AUC Curve")
        p = "outputs/plots/05_roc_auc_curves.png"
        if os.path.exists(p):
            st.image(p, use_column_width=True)

        st.subheader("Training History (LSTM)")
        p = "outputs/plots/02_lstm_training_history.png"
        if os.path.exists(p):
            st.image(p, use_column_width=True)


# ── Page 4: Live Prediction ───────────────────────────────────────────────────
elif page == "🔍 Live Prediction":
    st.title("Live Fraud Prediction")
    st.info("Enter transaction feature values and get an instant fraud prediction.")

    if models_ok is not True:
        st.error("Models not loaded. Run training/train.py first.")
    else:
        with st.form("prediction_form"):
            st.subheader("Transaction Features")
            col1, col2, col3 = st.columns(3)
            v_vals = {}
            for i in range(1, 29):
                col = [col1, col2, col3][(i - 1) % 3]
                v_vals[f"V{i}"] = col.number_input(f"V{i}", value=0.0, format="%.4f")
            amount = st.number_input("Amount (USD)", min_value=0.0, value=100.0, format="%.2f")
            submitted = st.form_submit_button("Analyze Transaction", type="primary")

        if submitted:
            features = np.array([[v_vals[f"V{i}"] for i in range(1, 29)] + [amount]])
            scaled = pre.scaler.transform(features)
            proba = float(rf.predict_proba(scaled)[0])

            from ml.risk_scorer import compute_risk_score, classify_risk
            score = float(compute_risk_score(np.array([proba]))[0])
            level = str(classify_risk(np.array([score]))[0])
            is_fraud = proba >= rf.threshold

            st.divider()
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Fraud Probability", f"{proba:.2%}")
            col2.metric("Risk Score",        f"{score:.1f}/100")
            col3.metric("Risk Level",        level)
            col4.metric("Verdict",
                        "FRAUD" if is_fraud else "LEGIT",
                        delta=None)

            if is_fraud:
                st.error(f"FRAUD DETECTED - Risk Score: {score:.1f}/100 ({level} Risk)")
            else:
                st.success(f"Transaction appears LEGITIMATE - Risk Score: {score:.1f}/100")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": "Fraud Risk Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#E91E63"},
                    "steps": [
                        {"range": [0, 30], "color": "#4CAF50"},
                        {"range": [30, 70], "color": "#FFC107"},
                        {"range": [70, 100], "color": "#F44336"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 4},
                                  "thickness": 0.75, "value": score},
                }
            ))
            st.plotly_chart(fig, use_container_width=True)


# ── Page 5: Risk Dashboard ────────────────────────────────────────────────────
elif page == "⚠️ Risk Dashboard":
    st.title("Risk Score Dashboard")

    if pred_df.empty:
        st.warning("No predictions found. Run training/train.py first.")
    else:
        risk_counts = pred_df["risk_level"].value_counts().reindex(["Low", "Medium", "High"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Low Risk",    f"{risk_counts.get('Low', 0):,}",
                  delta_color="normal")
        c2.metric("Medium Risk", f"{risk_counts.get('Medium', 0):,}",
                  delta_color="normal")
        c3.metric("High Risk",   f"{risk_counts.get('High', 0):,}",
                  delta_color="inverse")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(x=risk_counts.index, y=risk_counts.values,
                         color=risk_counts.index,
                         color_discrete_map=COLORS,
                         title="Transactions by Risk Level")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.histogram(pred_df, x="fraud_probability", nbins=50,
                               color="risk_level",
                               color_discrete_map=COLORS,
                               title="Fraud Probability Distribution",
                               barmode="overlay")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Highest Risk Transactions")
        top = pred_df.nlargest(20, "risk_score")[
            ["fraud_probability", "risk_score", "risk_level", "predicted_fraud", "actual_fraud"]
        ]
        st.dataframe(top.style.background_gradient(subset=["risk_score"], cmap="Reds"),
                     use_container_width=True)


# ── Page 6: Model Comparison ──────────────────────────────────────────────────
elif page == "📈 Model Comparison":
    st.title("LSTM vs Random Forest Comparison")

    lstm_m = meta.get("lstm_metrics", {})
    rf_m   = meta.get("rf_metrics", {})

    if not lstm_m:
        st.warning("No metrics found. Run training/train.py first.")
    else:
        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        lstm_vals = [lstm_m.get(m, 0) for m in metrics]
        rf_vals   = [rf_m.get(m, 0) for m in metrics]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="LSTM", x=metrics, y=lstm_vals,
                             marker_color="#E91E63"))
        fig.add_trace(go.Bar(name="Random Forest", x=metrics, y=rf_vals,
                             marker_color="#2196F3"))
        fig.update_layout(barmode="group", title="Model Performance Comparison",
                          yaxis=dict(range=[0, 1.05]))
        st.plotly_chart(fig, use_container_width=True)

        # Radar chart
        fig = go.Figure()
        for name, vals, color in [
            ("LSTM", lstm_vals, "#E91E63"),
            ("Random Forest", rf_vals, "#2196F3"),
        ]:
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=metrics + [metrics[0]],
                fill="toself", name=name, line_color=color,
            ))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])),
                          title="Model Radar Comparison")
        st.plotly_chart(fig, use_container_width=True)

        # Summary table
        st.subheader("Comparison Table")
        df_comp = pd.DataFrame({"LSTM": lstm_vals, "Random Forest": rf_vals},
                               index=metrics)
        st.dataframe(df_comp.style.highlight_max(axis=1, color="#c8e6c9"),
                     use_container_width=True)

        # Why recall matters
        st.subheader("Why Recall is Critical in Fraud Detection")
        st.info(
            "**Recall** (True Positive Rate) measures how many actual fraud cases we catch. "
            "A missed fraud = real financial loss. We prefer higher recall even at the cost "
            "of some false positives, because the cost of missing fraud far exceeds the cost "
            "of investigating a legitimate transaction."
        )

        p = "outputs/plots/07_model_comparison.png"
        if os.path.exists(p):
            st.image(p, use_column_width=True)
