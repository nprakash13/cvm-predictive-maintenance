import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest
from data_generator import generate_telemetry

st.set_page_config(page_title="Ayisra Predictive Maintenance POC", layout="wide")

st.title("Ayisra Smart Telemetry — Predictive Maintenance POC")
st.caption("Simulated IoT sensor stream + Isolation Forest anomaly detection (MVP Demo)")

# Sidebar controls
st.sidebar.header("Simulation Controls")
fault_mode = st.sidebar.selectbox(
    "Inject Early Fault (Last 48 hrs)",
    ["None", "Boiler Scale Buildup", "Pump Seal Leak", "Grinder Burr Wear"],
)
sensitivity = st.sidebar.slider("AI Alert Sensitivity (Contamination)", 0.01, 0.10, 0.04, 0.01)

# Option to swap in real CSV logs later
uploaded = st.sidebar.file_uploader("Upload Real Machine CSV (Optional)", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
else:
    df = generate_telemetry(days=14, fault=fault_mode)

# Run unsupervised AI anomaly detection
features = ["boiler_temp_c", "pump_pressure_bar", "grind_time_s", "boiler_current_a"]
model = IsolationForest(contamination=sensitivity, random_state=42)
df["anomaly_flag"] = model.fit_predict(df[features])
df["status"] = df["anomaly_flag"].map({1: "Normal", -1: "Anomaly"})

recent_anomalies = int((df.tail(24)["status"] == "Anomaly").sum())
health_score = max(0, 100 - recent_anomalies * 8)

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine Health Score", f"{health_score}%", delta="-At Risk" if health_score < 70 else "Healthy")
c2.metric("Anomalies (Last 24h)", recent_anomalies)
c3.metric("Total Cups (14 Days)", int(df["cups_dispensed"].sum()))
c4.metric(
    "Recommended Action",
    "Schedule PM Visit" if recent_anomalies >= 4 else "Continue Monitoring",
)

if recent_anomalies >= 4:
    st.error(
        f"**Alert:** Detected {recent_anomalies} anomalous cycles in the last 24 hours "
        f"(Active scenario: **{fault_mode}**). Dispatch technician before breakdown."
    )
else:
    st.success("All brew-unit, boiler, and pump parameters are within nominal bands.")

# Interactive Charts
metric_choice = st.selectbox("Inspect Sensor Curve", features, index=3)
fig = px.scatter(
    df,
    x="timestamp",
    y=metric_choice,
    color="status",
    color_discrete_map={"Normal": "#1f77b4", "Anomaly": "#d62728"},
    title=f"Live Sensor Drift & AI Flags: {metric_choice}",
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("View Raw Telemetry Table"):
    st.dataframe(df.tail(50), use_container_width=True)
