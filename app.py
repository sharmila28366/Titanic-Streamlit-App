
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Feature order must match Project 04
FEATURES = ["pclass", "sex", "age", "fare"]

# Load saved ML model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Main heading
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Predict passenger survival using a Machine Learning model."
)

st.divider()

# Passenger details
st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Fare",
    min_value=0,
    max_value=500,
    value=30
)

st.divider()

# Prediction button
if st.button("Predict Survival", type="primary"):

    try:
        # Check model file
        if not os.path.exists("model.joblib"):
            st.error("model.joblib file is missing!")
            st.stop()

        # Load model
        model = load_model()

        # Convert gender into numerical value
        sex_value = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Calculate survival probability
        probabilities = model.predict_proba(input_data)[0]

        survived_index = list(model.classes_).index(1)

        survival_probability = probabilities[survived_index]

        # Display results
        st.subheader("Prediction Result")

        st.metric(
            label="Estimated Survival Probability",
            value=f"{survival_probability:.2%}"
        )

        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.warning("Prediction: Not Survived")

        st.write("Selected Passenger Details:")
        st.dataframe(input_data)

    except FileNotFoundError:
        st.error("Model file not found. Add model.joblib to the project folder.")

    except Exception as e:
        st.error("Unable to make prediction.")
        st.exception(e)


# Footer
st.divider()

st.caption(
    "Educational example trained using the historical Titanic dataset. "
    "Predictions are not real-world advice."
)
