import json
import numpy as np
import streamlit as st

# --- Load the trained parameters ---
with open("model_params.json") as f:
    p = json.load(f)

feature_cols = p["feature_cols"]
means = np.array(p["means"])
stds = np.array(p["stds"])
weights = np.array(p["weights"])
bias = p["bias"]

def predict_dropout_prob(values: dict) -> float:
    """Standardize the inputs with training statistics, then apply the logistic model."""
    x = np.array([values[c] for c in feature_cols], dtype=float)
    z = (x - means) / stds
    score = z @ weights + bias
    return 1 / (1 + np.exp(-score))

# --- Page layout ---
st.set_page_config(page_title="Student Dropout Risk", page_icon="🎓")
st.title("Student Dropout Risk Predictor")
st.caption(
    "A research prototype trained on synthetic data. "
    "It is not a diagnostic tool and should not be used to make decisions about individual students."
)

st.subheader("Enter student details")
col1, col2 = st.columns(2)

with col1:
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 0.5)
    grade_avg = st.slider("Average grade (0-100)", 0.0, 100.0, 65.0, 0.5)
    late_assignments = st.number_input("Late assignments this term", 0, 30, 3)
    failed_courses = st.number_input("Failed courses so far", 0, 10, 0)

with col2:
    income_level = st.slider("Household income index (0 = low, 1 = high)", 0.0, 1.0, 0.5, 0.01)
    distance_km = st.slider("Distance from home to campus (km)", 0.0, 200.0, 10.0, 0.5)
    work_hours = st.slider("Paid work hours per week", 0.0, 60.0, 10.0, 0.5)

# --- Prediction ---
inputs = {
    "attendance_pct": attendance,
    "grade_avg": grade_avg,
    "late_assignments": late_assignments,
    "failed_courses": failed_courses,
    "income_level": income_level,
    "distance_km": distance_km,
    "work_hours": work_hours,
}

if st.button("Predict dropout risk", type="primary"):
    prob = predict_dropout_prob(inputs)
    st.metric("Estimated dropout probability", f"{prob * 100:.1f}%")
    st.progress(float(prob))

    if prob >= 0.5:
        st.error("Higher risk. Consider academic support, a check-in with an advisor, or a review of workload.")
    elif prob >= 0.25:
        st.warning("Moderate risk. Monitor attendance and grades over the next few weeks.")
    else:
        st.success("Lower risk based on these inputs.")

    st.caption(
        "The probability reflects the patterns in the synthetic training data. "
        "Real students depend on many factors that this model does not capture."
    )