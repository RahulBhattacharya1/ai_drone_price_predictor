import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/drone_price_model.pkl")

st.title("AI Drone Price Predictor")

control_range = st.number_input("Control Range (m)", min_value=10, max_value=1000, value=100)
weight = st.number_input("Weight (grams)", min_value=50, max_value=5000, value=500)

if st.button("Predict Price"):
    data = pd.DataFrame([[control_range, weight]], columns=["Control Range", "Weight"])
    pred = model.predict(data)[0]
    st.success(f"Predicted Drone Price: ₹{pred:,.0f}")
