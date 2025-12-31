import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the saved model and preprocessing tools
model = joblib.load('hotel_model.pkl')
scaler = joblib.load('scaler.pkl')
imputer = joblib.load('imputer.pkl')

st.title("Hotel Rating Predictor")
st.write("Enter hotel details to predict its review rating.")

# User Inputs
star_rating = st.slider("Hotel Star Rating", 1, 5, 3)
image_count = st.number_input("Number of Images", value=10)
room_count = st.number_input("Number of Rooms", value=20)
latitude = st.number_input("Latitude", value=15.0)
longitude = st.number_input("Longitude", value=73.0)

if st.button("Predict Rating"):
    # Prepare the input data
    input_data = np.array([[star_rating, image_count, room_count, latitude, longitude]])
    
    # Apply the same scaling used during training
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)
    
    st.success(f"The predicted Site Review Rating is: {prediction[0]:.2f}")