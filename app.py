import streamlit as st
import joblib
import numpy as np

model = joblib.load("dt_reg.pkl")

st.title("Ice Cream Revenue Prediction")

temp = st.number_input("Enter Temperature")

if st.button("Predict"):
    revenue = model.predict(np.array([[temp]]))
    st.success(f"Predicted Revenue: {revenue[0]:.2f}")
