
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

FEATURES = ['pclass', 'sex', 'age', 'fare']

# Configure page
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Load model only once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# Application heading
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Predict the probability of passenger survival "
    "using a Machine Learning model."
)

st.divider()

# Passenger inputs
st.subheader("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=25
)

fare = st.slider(
    "Ticket Fare",
    min_value=0,
    max_value=500,
    value=50
)

# Prediction button
if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        # Convert gender into numerical value
        gender_value = 1 if sex == "Female" else 0

        # Prepare input in training feature order
        input_data = pd.DataFrame(
            [[pclass, gender_value, age, fare]],
            columns=FEATURES
        )

        # Predict probability
        probabilities = model.predict_proba(input_data)[0]

        survival_index = list(model.classes_).index(1)
        chance = probabilities[survival_index]

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{chance:.1%}"
        )

        st.progress(float(chance))

        if prediction == 1:
            st.success("The model predicts: Likely to Survive")
        else:
            st.error("The model predicts: Unlikely to Survive")

    except FileNotFoundError:
        st.error("Model file missing. Please add model.joblib.")

    except Exception as e:
        st.error(f"Unable to generate prediction: {e}")

st.divider()

st.caption(
    "This educational application uses a Decision Tree "
    "Classifier trained on the Titanic dataset. "
    "Predictions are based on historical data and are not guarantees."
)
