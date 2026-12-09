import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

st.set_page_config(
    page_title="HealthSense AI",
    page_icon="💚",
    layout="wide"
)

st.title("HealthSense AI")
st.caption("Wearable Health Analytics and Machine Learning")

st.sidebar.header("Analysis Settings")

uploaded = st.sidebar.file_uploader(
    "Upload wearable CSV", type=["csv"]
)

try:
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_csv("data/wearable_data.csv")
except Exception:
    st.error("Unable to read the dataset.")
    st.stop()

features = [
    "heart_rate",
    "steps",
    "sleep_hours",
    "oxygen_level"
]

required = ["date"] + features

if not all(col in df.columns for col in required):
    st.error("Missing required dataset columns.")
    st.stop()

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required).copy()
df = df.sort_values("date")

if len(df) < 20:
    st.error("At least 20 valid records are required.")
    st.stop()

sensitivity = st.sidebar.slider(
    "Expected anomaly proportion",
    0.01, 0.20, 0.05, 0.01
)

model = IsolationForest(
    contamination=sensitivity,
    random_state=42
)

df["anomaly"] = model.fit_predict(df[features]) == -1

st.subheader("Health Overview")

a, b, c, d = st.columns(4)

a.metric("Average Heart Rate",
         f"{df['heart_rate'].mean():.1f} BPM")

b.metric("Daily Steps",
         f"{df['steps'].mean():,.0f}")

c.metric("Average Sleep",
         f"{df['sleep_hours'].mean():.1f} hrs")

d.metric("Unusual Records",
         int(df["anomaly"].sum()))

st.divider()

left, right = st.columns(2)

with left:
    st.plotly_chart(
        px.line(df, x="date", y="heart_rate",
                title="Heart Rate Trends"),
        width="stretch"
    )

with right:
    st.plotly_chart(
        px.bar(df, x="date", y="steps",
               title="Daily Physical Activity"),
        width="stretch"
    )

left, right = st.columns(2)

with left:
    st.plotly_chart(
        px.line(df, x="date", y="sleep_hours",
                title="Sleep Duration"),
        width="stretch"
    )

with right:
    st.plotly_chart(
        px.scatter(df, x="sleep_hours",
                   y="heart_rate",
                   color="anomaly",
                   title="AI Anomaly Detection"),
        width="stretch"
    )

st.subheader("Blood Oxygen Trends")

st.plotly_chart(
    px.line(df, x="date", y="oxygen_level"),
    width="stretch"
)

st.subheader("Detected Unusual Patterns")

st.dataframe(
    df[df["anomaly"]][required],
    width="stretch"
)

if uploaded is None and "simulated_anomaly" in df.columns:
    st.subheader("Machine Learning Evaluation")

    actual = df["simulated_anomaly"]
    predicted = df["anomaly"].astype(int)

    a, b = st.columns(2)

    a.metric(
        "Precision",
        f"{precision_score(actual, predicted, zero_division=0):.2%}"
    )

    b.metric(
        "Recall",
        f"{recall_score(actual, predicted, zero_division=0):.2%}"
    )

    st.caption(
        "Evaluation against simulated anomalies "
        "in the training dataset."
    )

st.subheader("Export Report")

st.download_button(
    "Download Analysis CSV",
    df.to_csv(index=False),
    "healthsense_report.csv",
    "text/csv"
)

st.info(
    "Educational research prototype using synthetic "
    "sample data. Not a medical diagnostic tool."
)
