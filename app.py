import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ---------------------------------------------------------
# 1. LOAD TRAINED MODEL
# ---------------------------------------------------------
model = load_model("student_pass_fail_model.keras")

# ---------------------------------------------------------
# 2. LOAD SCALER
# ---------------------------------------------------------
scaler = joblib.load("scaler.pkl")

# ---------------------------------------------------------
# 3. PAGE TITLE
# ---------------------------------------------------------

st.title("🎓 Student Pass / Fail Prediction")

st.write(
    "Enter the student's academic information "
    "to predict whether the student will Pass or Fail."
)

# ---------------------------------------------------------
# 4. GET INPUT FROM USER
# ---------------------------------------------------------
study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.5
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=85.0,
    step=1.0
)

previous_marks = st.number_input(
    "Previous Marks",
    min_value=0.0,
    max_value=100.0,
    value=72.0,
    step=1.0
)

# ---------------------------------------------------------
# 5. PREDICTION BUTTON
# ---------------------------------------------------------

if st.button("Predict Result"):

    # Create input array
    input_data = np.array(
        [[study_hours, attendance, previous_marks]]
    )

    # Apply the same scaling used during training
    input_scaled = scaler.transform(input_data)


    # Make prediction
    prediction_probability = model.predict(
        input_scaled,
        verbose=0
    )[0][0]

    # Convert probability into Pass/Fail
    if prediction_probability >= 0.5:

        st.success("🎉 Prediction: PASS")

        st.write(
            f"Pass Probability: "
            f"{prediction_probability * 100:.2f}%"
        )

    else:

        st.error("❌ Prediction: FAIL")

        st.write(
            f"Pass Probability: "
            f"{prediction_probability * 100:.2f}%"
        )