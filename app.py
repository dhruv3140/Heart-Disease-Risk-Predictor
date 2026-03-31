import streamlit as st
import pandas as pd
import joblib
import base64

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Heart Risk Predictor", layout="wide")

# -------------------- BACKGROUND + GLASS UI --------------------
def set_bg():
    with open("Gemini_Generated_Image_c6ekjqc6ekjqc6ek.png", "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    page_bg = f"""
    <style>

    /* FIX 1: Stable background */
    .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        /* REMOVE fixed → main culprit */
    }}

    /* FIX 2: Permanent overlay (no flicker) */
    .stApp::before {{
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.5);  /* consistent darkness */
        z-index: -1;
    }}

    /* FIX 3: Main container */
    .block-container {{
        background: rgba(0, 0, 0, 0.65);
        border-radius: 20px;
        padding: 30px;
        margin-top: 20px;
    }}

    /* Title */
    h1 {{
        
    color: white;
    text-shadow: 2px 2px 10px black;
    }}

    /* Subtitle */
    .subtitle {{
        text-align: center;
        color: #dddddd;
    }}

    /* Labels */
    label {{
        color: white !important;
        font-weight: 600;
    }}

    /* Button */
    .stButton>button {{
        background: linear-gradient(90deg, #00FFC6, #007BFF);
        color: white;
        border-radius: 12px;
        height: 50px;
        width: 100%;
        font-size: 18px;
    }}

    /* Expander fix */
    details {{
        background: rgba(0,0,0,0.7);
        border-radius: 10px;
        padding: 10px;
        color: white;
    }}

    </style>
    """

    st.markdown(page_bg, unsafe_allow_html=True)

set_bg()

# -------------------- LOAD MODEL --------------------
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# -------------------- HEADER --------------------
st.markdown("""
<div style="
    background: linear-gradient(90deg, rgba(0,0,0,0.8), rgba(0,0,0,0.4));
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 20px;
">
    <h1 style="
        color: white;
        margin: 0;
        font-size: 48px;
        font-weight: bold;
    ">
        ❤️ Heart Risk Predictor By Sarvagya
    </h1>
</div>
""", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered heart disease risk analysis</div>", unsafe_allow_html=True)

# -------------------- INFO --------------------
with st.expander("ℹ️ Understand Inputs"):
    st.markdown("""
    <div style="color:white; line-height:1.8;">
    <b>Age</b> → Your age<br>
    <b>Sex</b> → Male / Female<br>
    <b>Chest Pain</b> → Type of chest pain<br>
    <b>BP</b> → Blood pressure level<br>
    <b>Cholesterol</b> → Fat level in blood<br>
    <b>Sugar</b> → 1 = High, 0 = Normal<br>
    <b>Max HR</b> → Heart rate<br>
    <b>Angina</b> → Pain during exercise<br>
    <b>Oldpeak</b> → ECG reading<br>
    <b>ST Slope</b> → ECG slope<br>
    </div>
    """, unsafe_allow_html=True)

# -------------------- INPUTS --------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 40)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain", ["ATA", "NAP", "TA", "ASY"])
    fasting_bs = st.selectbox("High Sugar", [0, 1])
    exercise_angina = st.selectbox("Exercise Angina", ["Y", "N"])

with col2:
    resting_bp = st.number_input("Blood Pressure", 80, 200, 120)
    cholesterol = st.number_input("Cholesterol", 100, 600, 200)
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)
    oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# -------------------- PREDICTION --------------------
if st.button("🚀 Predict Now"):

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_columns]
    scaled = scaler.transform(df)
    prediction = model.predict(scaled)[0]

    if prediction == 1:
        st.markdown("<div class='result-box high'>⚠️ High Risk of Heart Disease</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-box low'>✅ Low Risk of Heart Disease</div>", unsafe_allow_html=True)