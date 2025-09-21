# geosentinel_demo.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time

# Page config
st.set_page_config(page_title="GeoSentinel AI", page_icon="⛰️", layout="wide")

# Title
st.title("⛰️ GeoSentinel AI: Rockfall Prediction Dashboard")
st.markdown("""
*Simulating real-time AI-powered rockfall risk assessment for open-pit mines.*
""")

# Initialize session state for data persistence
if 'sensor_data' not in st.session_state:
    # Create initial synthetic data
    time_points = pd.date_range(end=datetime.now(), periods=72, freq='H')
    initial_displacement = np.cumsum(np.random.normal(0.01, 0.005, len(time_points)))
    initial_vibration = np.abs(np.random.normal(0, 0.2, len(time_points)))
    initial_rainfall = np.random.gamma(1, 0.5, len(time_points))
    
    st.session_state.sensor_data = pd.DataFrame({
        'timestamp': time_points,
        'displacement_mm': initial_displacement,
        'vibration_g': initial_vibration,
        'rainfall_mm': initial_rainfall,
    })
    st.session_state.alerts = []
    st.session_state.last_update = datetime.now()

# Sidebar for controls
with st.sidebar:
    st.header("Controls")
    simulation_speed = st.slider("Data Update Speed (seconds)", 2, 10, 5)
    alert_threshold = st.slider("AI Alert Threshold", 0.5, 0.95, 0.75)
    
    if st.button("Simulate Data Spike", help="Trigger a synthetic sensor anomaly"):
        new_row = st.session_state.sensor_data.iloc[-1:].copy()
        new_row['timestamp'] = datetime.now()
        new_row['displacement_mm'] += 0.5  # Spike displacement
        new_row['vibration_g'] += 1.0      # Spike vibration
        st.session_state.sensor_data = pd.concat([st.session_state.sensor_data, new_row])
    
    if st.button("Reset Simulation"):
        st.session_state.clear()
        st.rerun()

# Function to simulate AI risk prediction
def predict_risk(data_row):
    # A simplified "AI model" for demonstration
    # In reality, this would be a trained XGBoost/LSTM model
    risk = 0.0
    risk += min(0.5, data_row['displacement_mm'] / 10.0)  # Displacement contribution
    risk += min(0.3, data_row['vibration_g'] / 3.0)       # Vibration contribution
    risk += min(0.2, data_row['rainfall_mm'] / 10.0)      # Rainfall contribution
    # Add some noise and randomness
    risk += np.random.normal(0, 0.05)
    return min(0.99, max(0.01, risk))

# Main dashboard layout
col1, col2 = st.columns([2, 1])

with col1:
    # Map placeholder
    st.subheader("Live Risk Map of Open-Pit Mine")
    # Simulate map data with random risk zones
    map_data = pd.DataFrame({
        'lat': [-25.2744 + np.random.normal(0, 0.01, 50)],
        'lon': [133.7751 + np.random.normal(0, 0.01, 50)],
        'risk': np.random.uniform(0, 1, 50)
    })
    fig = px.scatter_mapbox(map_data, lat="lat", lon="lon", color="risk",
                           color_continuous_scale="RdYlGn_r", size_max=15,
                           zoom=13, height=400)
    fig.update_layout(mapbox_style="open-street-map")
    fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
    st.plotly_chart(fig, use_container_width=True)
    
    # Sensor data time series
    st.subheader("Live Sensor Data Feed")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st.session_state.sensor_data['timestamp'], 
                            y=st.session_state.sensor_data['displacement_mm'],
                            name='Displacement (mm)'))
    fig.add_trace(go.Scatter(x=st.session_state.sensor_data['timestamp'], 
                            y=st.session_state.sensor_data['vibration_g'],
                            name='Vibration (g)', yaxis='y2'))
    fig.update_layout(
        yaxis=dict(title="Displacement (mm)"),
        yaxis2=dict(title="Vibration (g)", overlaying='y', side='right'),
        hovermode="x unified",
        height=300
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Risk gauge
    st.subheader("AI Risk Assessment")
    current_risk = predict_risk(st.session_state.sensor_data.iloc[-1])
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = current_risk,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Current Risk Probability"},
        gauge = {
            'axis': {'range': [0, 1]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 0.3], 'color': "green"},
                {'range': [0.3, 0.7], 'color': "yellow"},
                {'range': [0.7, 1], 'color': "red"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': alert_threshold}
        }
    ))
    fig.update_layout(height=250)
    st.plotly_chart(fig, use_container_width=True)
    
    # Alert system
    if current_risk > alert_threshold:
        alert_msg = f"🚨 HIGH RISK ALERT: {current_risk:.0%} probability of rockfall! Evacuate area."
        if alert_msg not in st.session_state.alerts:
            st.session_state.alerts.append(alert_msg)
            # In a real system, here you would call Twilio/SendGrid API
            st.toast(alert_msg, icon="🚨")
    
    st.subheader("Alert Log")
    for alert in reversed(st.session_state.alerts[-5:]):  # Show last 5 alerts
        st.error(alert)
    
    # Current readings
    st.subheader("Latest Sensor Readings")
    latest = st.session_state.sensor_data.iloc[-1]
    st.metric("Displacement", f"{latest['displacement_mm']:.2f} mm")
    st.metric("Vibration", f"{latest['vibration_g']:.3f} g")
    st.metric("Rainfall (24h)", f"{latest['rainfall_mm']:.1f} mm")

# Simulate live data updates
if time.time() - st.session_state.last_update.timestamp() > simulation_speed:
    # Generate new data point
    new_row = st.session_state.sensor_data.iloc[-1:].copy()
    new_row['timestamp'] = datetime.now()
    # Add gradual drift with some noise
    new_row['displacement_mm'] += np.random.normal(0.005, 0.002)
    new_row['vibration_g'] = np.abs(np.random.normal(0, 0.1))
    new_row['rainfall_mm'] = np.random.gamma(0.5, 0.3)
    
    st.session_state.sensor_data = pd.concat([st.session_state.sensor_data, new_row])
    st.session_state.last_update = datetime.now()
    st.rerun()  # Trigger a rerun to update the UI

st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | This is a simulation for demonstration purposes.")
