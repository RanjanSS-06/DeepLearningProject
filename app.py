from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


# Model and scaler files irukkura project folder
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "diabetes_model.keras"
SCALER_PATH = PROJECT_DIR / "diabetes_scaler.pkl"

st.set_page_config(page_title="Diabetes Prediction Demo", page_icon="🩺")

st.title("🩺 Diabetes Prediction Demo")
st.write("Enter the patient feature values to get a prediction.")
st.caption("This is an educational project demo only. It is not a medical diagnosis.")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        "Model/scaler files project folder-la kidaikkala. "
        "diabetes_model.keras and diabetes_scaler.pkl files check pannunga."
    )
    st.stop()

model, scaler = load_artifacts()

st.subheader("Patient feature values")

with st.form("prediction_form"):
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=250.0, value=120.0)
    blood_pressure = st.number_input(
        "Blood Pressure", min_value=0.0, max_value=150.0, value=70.0
    )
    skin_thickness = st.number_input(
        "Skin Thickness", min_value=0.0, max_value=100.0, value=20.0
    )
    insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=30.0)
    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        format="%.3f",
    )
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

    submitted = st.form_submit_button("Predict")

if submitted:
    input_df = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age,
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
    )

    # Training-la 0 values missing measurements-nu median-la fill pannom.
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for column in zero_cols:
        if input_df.at[0, column] == 0:
            input_df.at[0, column] = df_median = {
                "Glucose": 121.0,
                "BloodPressure": 72.0,
                "SkinThickness": 29.0,
                "Insulin": 125.0,
                "BMI": 32.0,
            }[column]

    scaled_input = scaler.transform(input_df)
    probability = float(model.predict(scaled_input, verbose=0)[0][0])
    prediction = int(probability >= 0.5)

    st.subheader("Prediction result")
    st.write(f"Model probability for diabetes class: **{probability:.1%}**")

    if prediction == 1:
        st.warning("Model prediction: Diabetes class (1)")
    else:
        st.success("Model prediction: Non-diabetes class (0)")

    st.caption(
        "This output is for educational purposes only. "
        "It is not a medical diagnosis. Consult a qualified healthcare professional "
        "for health-related decisions."
    )
