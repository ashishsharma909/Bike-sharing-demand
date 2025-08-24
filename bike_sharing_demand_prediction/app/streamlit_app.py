"""
Streamlit app for Bike Sharing Demand Prediction
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Helper functions (inline if helpers.py not available)
def preprocess_datetime_features(df):
    """Extract datetime features from datetime column"""
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Extract time features
    df['hour'] = df['datetime'].dt.hour
    df['day'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['quarter'] = df['datetime'].dt.quarter

    # Create cyclical features for hour and month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    return df

def get_feature_columns():
    """Get list of feature columns for model training"""
    return [
        'season', 'holiday', 'workingday', 'weather',
        'temp', 'atemp', 'humidity', 'windspeed',
        'hour', 'day', 'month', 'year', 'dayofweek', 'quarter',
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
    ]

# Page config
st.set_page_config(
    page_title="Bike Sharing Demand Predictor",
    page_icon="🚲",
    layout="wide"
)

# Title and description
st.title("🚲 Bike Sharing Demand Prediction")
st.markdown("Predict bike sharing demand based on weather and time features")

# Load model
@st.cache_resource
def load_model():
    model_path = "../models/bike_demand_pipeline.pkl"
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    else:
        st.error("Model not found! Please run the training notebook first to generate bike_demand_pipeline.pkl")
        return None

model = load_model()

if model is not None:
    # Sidebar for inputs
    st.sidebar.header("🔧 Input Features")

    # Date and time inputs
    st.sidebar.subheader("📅 Date & Time")
    input_date = st.sidebar.date_input("Date", datetime.now().date())
    input_hour = st.sidebar.slider("Hour", 0, 23, 12)

    # Weather inputs
    st.sidebar.subheader("🌤️ Weather Conditions")
    season = st.sidebar.selectbox(
        "Season", 
        [1, 2, 3, 4], 
        format_func=lambda x: {1: "🌸 Spring", 2: "☀️ Summer", 3: "🍂 Fall", 4: "❄️ Winter"}[x]
    )

    weather = st.sidebar.selectbox(
        "Weather", 
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "☀️ Clear/Partly Cloudy", 
            2: "🌫️ Mist/Cloudy", 
            3: "🌦️ Light Rain/Snow", 
            4: "⛈️ Heavy Rain/Snow"
        }[x]
    )

    # Environmental inputs
    st.sidebar.subheader("🌡️ Environmental")
    temp = st.sidebar.slider("Temperature (°C)", -10.0, 40.0, 20.0)
    atemp = st.sidebar.slider("Feels Like Temperature (°C)", -15.0, 45.0, 22.0)
    humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
    windspeed = st.sidebar.slider("Wind Speed", 0.0, 70.0, 12.0)

    # Other inputs
    st.sidebar.subheader("📋 Other Info")
    holiday = st.sidebar.selectbox("Holiday", [0, 1], format_func=lambda x: "❌ No" if x == 0 else "🎉 Yes")
    workingday = st.sidebar.selectbox("Working Day", [0, 1], format_func=lambda x: "❌ No" if x == 0 else "✅ Yes")

    # Create input dataframe
    input_datetime = datetime.combine(input_date, datetime.min.time().replace(hour=input_hour))

    input_data = {
        'datetime': input_datetime,
        'season': season,
        'holiday': holiday,
        'workingday': workingday,
        'weather': weather,
        'temp': temp,
        'atemp': atemp,
        'humidity': humidity,
        'windspeed': windspeed
    }

    input_df = pd.DataFrame([input_data])

    # Process datetime features
    input_df = preprocess_datetime_features(input_df)

    # Get features for prediction
    feature_cols = get_feature_columns()
    X_input = input_df[feature_cols]

    # Main content area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🎯 Single Prediction")

        if st.button("🔮 Predict Demand", type="primary", use_container_width=True):
            try:
                prediction = model.predict(X_input)[0]

                # Display prediction with styling
                st.success(f"### 🚲 Predicted Bike Demand: **{int(prediction)}** bikes")

                # Show input summary
                weather_labels = {1: "Clear/Partly Cloudy", 2: "Mist/Cloudy", 3: "Light Rain/Snow", 4: "Heavy Rain/Snow"}
                season_labels = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}

                st.info(f"""
                **📊 Prediction Details:**
                - 📅 Date: {input_date}
                - 🕐 Hour: {input_hour}:00
                - 🌡️ Temperature: {temp}°C (feels like {atemp}°C)
                - 🌤️ Weather: {weather_labels[weather]}
                - 🌿 Season: {season_labels[season]}
                - 💧 Humidity: {humidity}%
                - 💨 Wind Speed: {windspeed}
                """)

                # Demand level indicator
                if prediction < 50:
                    st.warning("🔵 Low demand expected")
                elif prediction < 200:
                    st.info("🟡 Moderate demand expected")
                else:
                    st.error("🔴 High demand expected")

            except Exception as e:
                st.error(f"Error making prediction: {e}")

    with col2:
        st.subheader("📈 24-Hour Forecast")

        if st.button("🔄 Generate 24h Forecast", use_container_width=True):
            try:
                # Create 24-hour forecast data
                forecast_data = []
                base_datetime = datetime.combine(input_date, datetime.min.time())

                for hour in range(24):
                    forecast_datetime = base_datetime.replace(hour=hour)
                    forecast_row = {
                        'datetime': forecast_datetime,
                        'season': season,
                        'holiday': holiday,
                        'workingday': workingday,
                        'weather': weather,
                        'temp': temp,
                        'atemp': atemp,
                        'humidity': humidity,
                        'windspeed': windspeed
                    }
                    forecast_data.append(forecast_row)

                forecast_df = pd.DataFrame(forecast_data)
                forecast_df = preprocess_datetime_features(forecast_df)

                X_forecast = forecast_df[feature_cols]
                predictions = model.predict(X_forecast)

                # Create forecast chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=forecast_df['hour'],
                    y=predictions,
                    mode='lines+markers',
                    name='Predicted Demand',
                    line=dict(color='#1f77b4', width=3),
                    marker=dict(size=8, color='#1f77b4'),
                    hovertemplate='<b>Hour:</b> %{x}:00<br><b>Demand:</b> %{y:.0f} bikes<extra></extra>'
                ))

                fig.update_layout(
                    title="📈 24-Hour Bike Demand Forecast",
                    xaxis_title="Hour of Day",
                    yaxis_title="Predicted Demand (bikes)",
                    template="plotly_white",
                    height=400,
                    showlegend=False
                )

                fig.update_xaxis(dtick=2)

                st.plotly_chart(fig, use_container_width=True)

                # Show forecast summary
                peak_hour = forecast_df.loc[predictions.argmax(), 'hour']
                min_hour = forecast_df.loc[predictions.argmin(), 'hour']

                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("🔥 Peak Demand", f"{int(predictions.max())} bikes", f"at {peak_hour}:00")
                with col_b:
                    st.metric("📉 Lowest Demand", f"{int(predictions.min())} bikes", f"at {min_hour}:00")
                with col_c:
                    st.metric("📊 Average Demand", f"{int(predictions.mean())} bikes", f"over 24 hours")

            except Exception as e:
                st.error(f"Error generating forecast: {e}")

    # Feature importance section
    st.subheader("📊 Model Insights")

    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True)

        # Select top 10 features
        top_features = importance_df.tail(10)

        fig_importance = px.bar(
            top_features, 
            x='importance', 
            y='feature',
            orientation='h',
            title="🎯 Top 10 Most Important Features",
            color='importance',
            color_continuous_scale='viridis'
        )
        fig_importance.update_layout(
            height=400,
            showlegend=False,
            xaxis_title="Feature Importance",
            yaxis_title="Features"
        )
        st.plotly_chart(fig_importance, use_container_width=True)

        # Show feature importance table
        with st.expander("📋 View All Feature Importance"):
            st.dataframe(importance_df.sort_values('importance', ascending=False), use_container_width=True)

    # Model information
    with st.expander("ℹ️ Model Information"):
        try:
            model_info = joblib.load('../models/model_info.pkl')
            st.json(model_info)
        except:
            st.write(f"**Model Type:** {type(model).__name__}")
            st.write(f"**Features Used:** {len(feature_cols)}")
            st.write(f"**Feature List:** {', '.join(feature_cols)}")

else:
    st.warning("⚠️ Model not found! Please train the model first by running the Jupyter notebook.")
    st.markdown("""
    ### 📝 Steps to get started:
    1. Download the Kaggle Bike Sharing Demand dataset
    2. Place `train.csv` and `test.csv` in the `data/` folder
    3. Run the Jupyter notebook to train the model
    4. Come back here to make predictions!
    """)
