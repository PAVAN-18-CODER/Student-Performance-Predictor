import streamlit as st
import joblib
import numpy as np
import os

# ── Page Config ──────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Predictor")
st.markdown("Predict a student's academic performance based on study habits and lifestyle.")

# ── Load Model ───────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("outputs/model.pkl")

if not os.path.exists("outputs/model.pkl"):
    st.error("Model not found! Please run `python model.py` first.")
    st.stop()

model = load_model()

# ── Input Form ───────────────────────────────
st.subheader("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    study_hours      = st.slider("Study Hours per Day", 1, 10, 5)
    attendance       = st.slider("Attendance (%)", 50, 100, 80)
    assignments      = st.slider("Assignments Completed (%)", 40, 100, 85)

with col2:
    sleep_hours      = st.slider("Sleep Hours per Day", 4, 10, 7)
    previous_score   = st.slider("Previous Exam Score", 40, 100, 70)
    extracurricular  = st.selectbox("Participates in Extracurricular?", ["Yes", "No"])

extra = 1 if extracurricular == "Yes" else 0

# ── Predict ──────────────────────────────────
if st.button("🔍 Predict Performance"):
    features = np.array([[study_hours, attendance, assignments, sleep_hours, extra, previous_score]])
    result = model.predict(features)[0]
    labels = {0: ("🔴 Low", "red"), 1: ("🟡 Medium", "orange"), 2: ("🟢 High", "green")}
    label, color = labels.get(result, ("Unknown", "gray"))

    st.markdown(f"### Predicted Performance: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)

    # Show feature importance image if available
    if os.path.exists("outputs/feature_importance.png"):
        st.subheader("📊 Feature Importance")
        st.image("outputs/feature_importance.png")

    if os.path.exists("outputs/confusion_matrix.png"):
        st.subheader("📉 Confusion Matrix")
        st.image("outputs/confusion_matrix.png")
