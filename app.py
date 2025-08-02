import streamlit as st
import joblib

st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("🎓 Student Performance Predictor")

model = joblib.load("student_model.pkl")

math = st.slider("Math Score", 0, 100, 70)
reading = st.slider("Reading Score", 0, 100, 70)
writing = st.slider("Writing Score", 0, 100, 70)
prep = st.selectbox("Test Preparation Course", ["None", "Completed"])
gender = st.selectbox("Gender", ["Male", "Female"])

# Convert input
prep_val = 0 if prep == "None" else 1
gender_val = 0 if gender == "Male" else 1

input_data = [[math, reading, writing, prep_val, gender_val]]

prediction = model.predict(input_data)[0]
label = "High Performer ✅" if prediction == 1 else "Needs Improvement ⚠️"

st.markdown(f"### 📊 Predicted Category: **{label}**")
