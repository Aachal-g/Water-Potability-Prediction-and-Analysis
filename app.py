import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# Load trained artifacts
# -------------------------------
rf_model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Water Potability Prediction",
    layout="centered"
)

st.title("💧 Water Potability Prediction System")
st.markdown("Predict **Potable / Not Potable**, health risk, treatment, and usage.")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("🔢 Enter Water Quality Parameters")

ph = st.sidebar.number_input("pH", 0.0, 14.0, 7.0)
hardness = st.sidebar.number_input("Hardness", 0.0, 500.0, 150.0)
TDS = st.sidebar.number_input("TDS (mg/L)", 0.0, 2000.0, 300.0)
chloramines = st.sidebar.number_input("Chloramines", 0.0, 10.0, 2.0)
sulfate = st.sidebar.number_input("Sulfate", 0.0, 500.0, 150.0)
organic_carbon = st.sidebar.number_input("Organic Carbon", 0.0, 30.0, 5.0)
turbidity = st.sidebar.number_input("Turbidity", 0.0, 10.0, 3.0)
air_temperature = st.sidebar.number_input("Air Temperature (°C)", -10.0, 50.0, 25.0)

color = st.sidebar.selectbox(
    "Water Color",
    ["Colourless", "Near Colorless", "Faint Yellow", "Light Yellow"]
)

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("🔍 Predict Water Quality"):

    # Create input dataframe
    input_data = {
        "ph": ph,
        "hardness": hardness,
        "TDS": TDS,
        "chloramines": chloramines,
        "sulfate": sulfate,
        "organic_carbon": organic_carbon,
        "turbidity": turbidity,
        "air_temperature": air_temperature,
        "color": color
    }

    input_df = pd.DataFrame([input_data])

    # Encode categorical feature
    input_df = pd.get_dummies(input_df)

    # Align columns with training data
    input_df = input_df.reindex(columns=features, fill_value=0)

    # Prediction
    prediction = rf_model.predict(input_df)[0]
    probability = rf_model.predict_proba(input_df)[0][1]

    # -------------------------------
    # Rule-based outputs
    # -------------------------------
    if probability < 0.3:
        health_risk = "🔴 High Risk"
    elif probability < 0.6:
        health_risk = "🟠 Moderate Risk"
    else:
        health_risk = "🟢 Low Risk"

    if ph < 6.5 or ph > 8.5:
        treatment = "pH Correction Required"
    elif TDS > 500:
        treatment = "RO Filtration Recommended"
    else:
        treatment = "Basic Filtration Sufficient"

    if probability >= 0.7:
        usage = "Drinking & Cooking"
    elif probability >= 0.4:
        usage = "Domestic Use"
    else:
        usage = "Industrial / Agriculture"

    # -------------------------------
    # Display Results
    # -------------------------------
    st.subheader("📊 Prediction Results")

    st.write("**Potability:**", "✅ Potable" if prediction == 1 else "❌ Not Potable")
    st.write("**Potability Probability:**", round(probability, 3))
    st.write("**Health Risk Level:**", health_risk)
    st.write("**Treatment Recommendation:**", treatment)
    st.write("**Suggested Water Usage:**", usage)