import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="medical_symbol",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .title-container {
        text-align: center;
        padding: 1.5rem 0;
    }
    .subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    div.stButton > button {
        width: 100%;
        background-color: #2563eb;
        color: white;
        font-weight: 600;
        padding: 0.6rem;
        border-radius: 8px;
        border: none;
        font-size: 1rem;
    }
    div.stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-top: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

model = joblib.load("diabetes_model.pkl")
feature_names = joblib.load("feature_names.pkl")

st.markdown("<div class=\'title-container\'><h1>Diabetes Risk Prediction</h1></div>", unsafe_allow_html=True)
st.markdown("<div class=\'subtitle\'>Enter patient information below to assess diabetes risk using a machine learning model.</div>", unsafe_allow_html=True)

st.divider()

st.subheader("Basic Information")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=1, max_value=100, value=30)
with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])

st.divider()

st.subheader("Symptoms")
st.caption("Select \'Yes\' if the patient is currently experiencing the symptom.")

symptoms = [
    "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
    "Polyphagia", "Genital thrush", "visual blurring", "Itching",
    "Irritability", "delayed healing", "partial paresis",
    "muscle stiffness", "Alopecia", "Obesity"
]

symptom_values = {}
col1, col2 = st.columns(2)

for i, symptom in enumerate(symptoms):
    with (col1 if i % 2 == 0 else col2):
        symptom_values[symptom] = st.selectbox(
            symptom.replace("_", " ").title(),
            ["No", "Yes"],
            key=symptom
        )

st.divider()

if st.button("Predict Result"):
    input_data = {
        "Age": age,
        "Gender": 1 if gender == "Male" else 0
    }
    for symptom in symptoms:
        input_data[symptom] = 1 if symptom_values[symptom] == "Yes" else 0

    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_names]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.markdown(f"""
            <div class="result-box" style="background-color:#fee2e2; border:1px solid #fca5a5;">
                <h3 style="color:#b91c1c; margin:0;">High Risk of Diabetes</h3>
                <p style="color:#991b1b; margin-top:0.5rem; font-size:1.1rem;">
                    Predicted Probability: <b>{probability*100:.2f}%</b>
                </p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="result-box" style="background-color:#dcfce7; border:1px solid #86efac;">
                <h3 style="color:#15803d; margin:0;">Low Risk of Diabetes</h3>
                <p style="color:#166534; margin-top:0.5rem; font-size:1.1rem;">
                    Predicted Probability: <b>{probability*100:.2f}%</b>
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.caption("This tool is for educational purposes only and is not a substitute for professional medical diagnosis.")

st.divider()
st.caption("Built with Random Forest Classifier | Early Stage Diabetes Risk Prediction Dataset (UCI)")
