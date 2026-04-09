import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from forecaster import SalesForecaster
from utils import generate_sample_data, get_kpis
import base64

# Page Configuration
st.set_page_config(
    page_title="Sales & Demand Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("styles.css")

# Sidebar
st.sidebar.title("🛠️ Configuation")
st.sidebar.markdown("Adjust parameters below to see the forecast update in real-time.")

data_source = st.sidebar.radio("Data Source", ["Use Sample Data", "Upload CSV"])
forecast_horizon = st.sidebar.slider("Forecast Horizon (Days)", 7, 180, 90)
history_size = st.sidebar.slider("History to Generate (Days)", 365, 1000, 730)

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your sales CSV (ds, y)", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Showing sample data until you upload a file.")
        df = generate_sample_data(history_size)
else:
    df = generate_sample_data(history_size)

# Header
st.title("📈 Sales & Demand Forecasting")
st.markdown("Predicting future business demand using historical time-series patterns and deep learning seasonal analysis.")

# Model Training & Prediction
with st.spinner("Training model and generating forecast..."):
    forecaster = SalesForecaster()
    forecaster.fit(df)
    forecast = forecaster.predict(periods=forecast_horizon)
    kpis = get_kpis(df, forecast)

# KPI Section
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""<div class="metric-container">
        <div class="metric-label">Historical Total Sales</div>
        <div class="metric-value">{kpis['Total Sales (Hist)']}</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""<div class="metric-container">
        <div class="metric-label">Avg Daily (Last 30d)</div>
        <div class="metric-value">{kpis['30-Day Avg']}</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""<div class="metric-container">
        <div class="metric-label">Forecast (Next Month)</div>
        <div class="metric-value">{kpis['Predicted Next Month']}</div>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown(f"""<div class="metric-container">
        <div class="metric-label">Growth Trend</div>
        <div class="metric-value" style="color: {'#22c55e' if '+' in kpis['Growth Trend'] else '#ef4444'}">{kpis['Growth Trend']}</div>
    </div>""", unsafe_allow_html=True)

# Main Forecast Chart
st.markdown('<div class="chart-header">Interactive Sales Forecast</div>', unsafe_allow_html=True)

fig = go.Figure()

# Historical Data
fig.add_trace(go.Scatter(
    x=df['ds'], y=df['y'],
    name='Actual Sales',
    line=dict(color='#94a3b8', width=2),
    mode='lines+markers',
    marker=dict(size=4)
))

# Forecasted Data
fig.add_trace(go.Scatter(
    x=forecast['ds'], y=forecast['yhat'],
    name='Forecast',
    line=dict(color='#3b82f6', width=3, dash='dash')
))

# Confidence Intervals
fig.add_trace(go.Scatter(
    x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
    y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
    fill='toself',
    fillcolor='rgba(59, 130, 246, 0.1)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='95% Confidence'
))

fig.update_layout(
    template='plotly_dark',
    height=500,
    margin=dict(l=20, r=20, t=20, b=20),
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)

# Insights Section
st.markdown('<div class="chart-header">Deep Insights & Seasonality</div>', unsafe_allow_html=True)
tab1, tab2 = st.tabs(["📊 Yearly Trends", "🗓️ Weekly Patterns"])

with tab1:
    st.markdown("This chart shows how sales fluctuate across different months of the year.")
    # Extract yearly seasonality if available
    if 'yearly' in forecast.columns:
        yearly_fig = go.Figure()
        # Representative year (2024)
        sample_yearly = forecast[forecast['ds'].dt.year == 2024].copy()
        fig_year = go.Figure()
        fig_year.add_trace(go.Scatter(x=sample_yearly['ds'], y=sample_yearly['yearly'], line=dict(color='#f59e0b', width=3)))
        fig_year.update_layout(template='plotly_dark', height=300, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_year, use_container_width=True)
    else:
        st.write("Insufficient data to determine yearly seasonality.")

with tab2:
    st.markdown("Analyze performance differences by day of the week.")
    if 'weekly' in forecast.columns:
        # Get one week from forecast
        sample_weekly = forecast.tail(7).copy()
        sample_weekly['day'] = sample_weekly['ds'].dt.day_name()
        
        # Sort by standard weekday order
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        fig_week = go.Figure()
        fig_week.add_trace(go.Bar(
            x=sample_weekly['day'], 
            y=sample_weekly['weekly'],
            marker_color='#10b981'
        ))
        fig_week.update_layout(template='plotly_dark', height=300, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_week, use_container_width=True)

# Download CSV
st.sidebar.markdown("---")
csv = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(index=False)
st.sidebar.download_button(
    label="📥 Download Forecast (CSV)",
    data=csv,
    file_name='sales_forecast.csv',
    mime='text/csv',
)
