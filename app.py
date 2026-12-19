import json
import numpy as np
import pandas as pd
import streamlit as st

# --- Page setup ---
st.set_page_config(page_title="Student Dropout Risk", page_icon="🎓", layout="wide")

# --- Styling: larger text and clear structure ---
st.markdown(
    """
    <style>
    html, body, [class*="css"] {font-size: 18px;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px;}
    [data-testid="stWidgetLabel"] p {font-size: 1.1rem !important; font-weight: 600;}
    [data-testid="stSidebar"] h2 {font-size: 1.6rem;}
    .hero {
        background: linear-gradient(120deg, #1e3a8a, #2563eb);
        color: white; padding: 2rem 2.2rem; border-radius: 16px; margin-bottom: 1.8rem;
    }
    .hero h1 {color: white; margin: 0; font-size: 2.6rem;}
    .hero p {color: #dbeafe; margin: 0.6rem 0 0 0; font-size: 1.25rem;}
    .result-card {
        border-radius: 16px; padding: 2rem; text-align: center; color: white;
        min-height: 300px; display: flex; flex-direction: column; justify-content: center;
    }
    .result-card .label {font-size: 1.3rem; opacity: 0.95;}
    .result-card .value {font-size: 4.8rem; font-weight: 800; line-height: 1.1;}
    .result-card .advice {font-size: 1.25rem; margin-top: 0.8rem;}
    .low {background: linear-gradient(135deg, #15803d, #22c55e);}
    .mid {background: linear-gradient(135deg, #b45309, #f59e0b);}
    .high {background: linear-gradient(135deg, #b91c1c, #ef4444);}
    .waiting {
        border-radius: 16px; padding: 2rem; text-align: center; min-height: 300px;
        display: flex; flex-direction: column; justify-content: center;
        background: #f1f5f9; color: #334155; border: 2px dashed #94a3b8;
    }
    .waiting .title {font-size: 1.6rem; font-weight: 700;}
    .waiting .text {font-size: 1.2rem; margin-top: 0.6rem;}
    .section-title {font-size: 1.6rem; font-weight: 700; margin-bottom: 0.2rem;}
    .section-note {font-size: 1.1rem; color: #475569; margin-bottom: 1rem;}
    .disclaimer {
        color: #475569; font-size: 1.05rem; margin-top: 2.5rem;
        border-top: 2px solid #e2e8f0; padding-top: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load the trained parameters ---
with open("model_params.json") as f:
    p = json.load(f)

feature_cols = p["feature_cols"]
means = np.array(p["means"])
stds = np.array(p["stds"])
weights = np.array(p["weights"])
bias = p["bias"]

# Readable names for the chart
LABELS = {
    "attendance_pct": "Attendance",
    "grade_avg": "Average grade",
    "late_assignments": "Late assignments",
    "failed_courses": "Failed courses",
    "income_level": "Household income",
    "distance_km": "Distance to campus",
    "work_hours": "Paid work hours",
}

def predict(values: dict):
    """Return the dropout probability and each feature's contribution to the score."""
    x = np.array([values[c] for c in feature_cols], dtype=float)
    z = (x - means) / stds
    contributions = z * weights
    score = contributions.sum() + bias
    prob = 1 / (1 + np.exp(-score))
    return prob, dict(zip(feature_cols, contributions))

# --- Hero banner ---
st.markdown(
    """
    <div class="hero">
        <h1>🎓 Student Dropout Risk Predictor</h1>
        <p>Enter a student's details in the left panel, then click Predict to see the estimated risk.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: inputs inside a form, so results update only on Predict ---
st.sidebar.header("Student details")
with st.sidebar.form("student_form"):
    st.markdown("#### Academic")
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 0.5)
    grade_avg = st.slider("Average grade (0-100)", 0.0, 100.0, 65.0, 0.5)
    late_assignments = st.number_input("Late assignments this term", 0, 30, 3)
    failed_courses = st.number_input("Failed courses so far", 0, 10, 0)

    st.markdown("#### Circumstances")
    income_level = st.slider("Household income index (0 = low, 1 = high)", 0.0, 1.0, 0.5, 0.01)
    distance_km = st.slider("Distance from home to campus (km)", 0.0, 200.0, 10.0, 0.5)
    work_hours = st.slider("Paid work hours per week", 0.0, 60.0, 10.0, 0.5)

    submitted = st.form_submit_button("Predict dropout risk", type="primary", use_container_width=True)

# Store the result so it stays on screen after the user interacts with other widgets
if submitted:
    inputs = {
        "attendance_pct": attendance,
        "grade_avg": grade_avg,
        "late_assignments": late_assignments,
        "failed_courses": failed_courses,
        "income_level": income_level,
        "distance_km": distance_km,
        "work_hours": work_hours,
    }
    st.session_state["result"] = predict(inputs)

# --- Main area ---
left, right = st.columns([1, 1.2], gap="large")

with left:
    st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">Estimated probability of dropping out</div>', unsafe_allow_html=True)

    if "result" not in st.session_state:
        st.markdown(
            """
            <div class="waiting">
                <div class="title">No prediction yet</div>
                <div class="text">Set the student's details in the left panel and click
                <b>Predict dropout risk</b>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        prob, contributions = st.session_state["result"]
        if prob >= 0.5:
            css_class = "high"
            advice = "Higher risk. Consider academic support, an advisor check-in, or a workload review."
        elif prob >= 0.25:
            css_class = "mid"
            advice = "Moderate risk. Monitor attendance and grades over the next few weeks."
        else:
            css_class = "low"
            advice = "Lower risk based on these inputs."

        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <div class="label">Dropout probability</div>
                <div class="value">{prob * 100:.1f}%</div>
                <div class="advice">{advice}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right:
    st.markdown('<div class="section-title">What is driving this result?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Bars to the right increase risk. Bars to the left reduce it.</div>',
        unsafe_allow_html=True,
    )
    if "result" in st.session_state:
        _, contributions = st.session_state["result"]
        chart_df = pd.DataFrame(
            {
                "Factor": [LABELS[k] for k in contributions],
                "Effect on risk": list(contributions.values()),
            }
        ).set_index("Factor").sort_values("Effect on risk")
        st.bar_chart(chart_df, horizontal=True, height=380)
    else:
        st.info("The chart will appear here after you run a prediction.")

# --- Disclaimer ---
st.markdown(
    """
    <div class="disclaimer">
    <b>Research prototype.</b> This tool was trained on synthetic data and reflects patterns in that
    data, not real students. It is not a diagnostic tool and should not be used to make decisions
    about individual students.
    </div>
    """,
    unsafe_allow_html=True,
)
