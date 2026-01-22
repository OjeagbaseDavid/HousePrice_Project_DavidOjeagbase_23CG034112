import streamlit as st
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("model/house_price_model.pkl")
scaler = joblib.load("model/house_scaler.pkl")

st.title("House Price Prediction System")
st.write("Enter the house details below to predict the sale price:")

# Input features
overall_qual = st.number_input("Overall Quality (1-10)", min_value=1, max_value=10, value=5)
gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=200, max_value=10000, value=1500)
total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=5000, value=1000)
garage_cars = st.number_input("Garage Cars", min_value=0, max_value=5, value=2)
full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=5, value=2)
year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)

# Predict button
if st.button("Predict Price"):
    # Create input array
    input_data = np.array([[overall_qual, gr_liv_area, total_bsmt_sf, garage_cars, full_bath, year_built]])
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)
    
    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
