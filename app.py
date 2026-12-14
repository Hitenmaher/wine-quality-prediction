
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/wine_quality_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

# Application heading
st.title("🍷 Wine Quality Prediction System")
st.write(
    "Predict wine quality using physicochemical properties "
    "and a trained Random Forest machine learning model."
)

st.info(
    "This application provides an estimated quality score. "
    "It does not replace professional wine tasting or laboratory testing."
)

# Input section
st.header("Enter Wine Characteristics")

col1, col2 = st.columns(2)

with col1:
    fixed_acidity = st.number_input(
        "Fixed Acidity", min_value=0.0, value=7.0
    )
    volatile_acidity = st.number_input(
        "Volatile Acidity", min_value=0.0, value=0.30
    )
    citric_acid = st.number_input(
        "Citric Acid", min_value=0.0, value=0.30
    )
    residual_sugar = st.number_input(
        "Residual Sugar", min_value=0.0, value=5.0
    )
    chlorides = st.number_input(
        "Chlorides", min_value=0.0, value=0.05
    )
    free_sulfur_dioxide = st.number_input(
        "Free Sulfur Dioxide", min_value=0.0, value=30.0
    )

with col2:
    total_sulfur_dioxide = st.number_input(
        "Total Sulfur Dioxide", min_value=0.0, value=115.0
    )
    density = st.number_input(
        "Density", min_value=0.0, value=0.9950,
        format="%.4f"
    )
    pH = st.number_input(
        "pH", min_value=0.0, value=3.20
    )
    sulphates = st.number_input(
        "Sulphates", min_value=0.0, value=0.50
    )
    alcohol = st.number_input(
        "Alcohol (%)", min_value=0.0, value=10.5
    )
    wine_color = st.selectbox(
        "Wine Colour", ["white", "red"]
    )

# Prediction
if st.button("Predict Wine Quality", type="primary"):

    input_data = pd.DataFrame([{
        "fixed acidity": fixed_acidity,
        "volatile acidity": volatile_acidity,
        "citric acid": citric_acid,
        "residual sugar": residual_sugar,
        "chlorides": chlorides,
        "free sulfur dioxide": free_sulfur_dioxide,
        "total sulfur dioxide": total_sulfur_dioxide,
        "density": density,
        "pH": pH,
        "sulphates": sulphates,
        "alcohol": alcohol,
        "wine_color": wine_color
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.success("Prediction completed successfully!")

        st.metric(
            label="Predicted Wine Quality",
            value=f"{prediction:.2f} / 10"
        )

        st.caption(
            "The predicted score is a regression estimate "
            "and may contain decimal values."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")

# Model information
st.divider()

st.subheader("Model Performance")

metric_col1, metric_col2, metric_col3 = st.columns(3)

metric_col1.metric("MAE", "0.5086")
metric_col2.metric("RMSE", "0.6640")
metric_col3.metric("R² Score", "0.4136")

st.caption(
    "Performance values are from the held-out test dataset. "
    "Actual predictions may differ from laboratory or expert assessments."
)

st.subheader("About This Project")

st.write(
    "This academic project uses the UCI Wine Quality dataset "
    "to investigate whether physicochemical measurements can "
    "help estimate wine quality. A Random Forest Regressor was "
    "selected after comparison with other regression models."
)
