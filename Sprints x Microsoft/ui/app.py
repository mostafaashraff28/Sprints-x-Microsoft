import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Heart Disease Risk", page_icon="❤️", layout="centered")
st.title("Heart Disease Risk — ML Predictor")

MODEL_PATH = Path("models/final_model.pkl")

@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)

model = load_model(MODEL_PATH)

if model is None:
    st.error(
        "Model file not found at `models/final_model.pkl`.\n\n"
        "Train the model first (e.g., run `python src/train.py`) to generate it."
    )
    st.stop()

st.caption("The form below matches the classic UCI Cleveland feature schema.")

st.subheader("Enter Patient Data")
with st.form("patient_form"):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        age = st.number_input("Age", min_value=20, max_value=100, value=54, step=1)
        trestbps = st.number_input("Resting BP (trestbps)", min_value=80, max_value=240, value=130, step=1)
        chol = st.number_input("Serum Cholesterol (chol)", min_value=100, max_value=700, value=250, step=1)
        thalach = st.number_input("Max Heart Rate (thalach)", min_value=60, max_value=240, value=150, step=1)
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

    with col2:
        sex = st.selectbox("Sex", options=[0, 1], index=1, help="0=female, 1=male")
        cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], index=0)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[0, 1], index=0)
        restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2], index=1)
        exang = st.selectbox("Exercise Induced Angina (exang)", options=[0, 1], index=0)
        slope = st.selectbox("Slope of Peak Exercise ST Segment (slope)", options=[0, 1, 2], index=1)
        ca = st.selectbox("Number of Major Vessels (0–4) (ca)", options=[0, 1, 2, 3, 4], index=0)
        thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], index=2)

    submitted = st.form_submit_button("Predict Risk")

if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "trestbps": trestbps,
        "chol": chol,
        "thalach": thalach,
        "oldpeak": oldpeak,
        "sex": sex,
        "cp": cp,
        "fbs": fbs,
        "restecg": restecg,
        "exang": exang,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    try:
        pred = model.predict(input_df)[0]
        proba = None
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(input_df)[0, 1])

        st.success(f"Prediction: {'Disease' if pred == 1 else 'No Disease'}")
        if proba is not None:
            st.progress(min(max(proba, 0.0), 1.0))
            st.info(f"Estimated probability of disease: **{proba:.2%}**")

        with st.expander("Show input features"):
            st.dataframe(input_df.T, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption(
    "This app expects a scikit-learn Pipeline saved at `models/final_model.pkl` "
    "that was trained on columns: "
    "`age, trestbps, chol, thalach, oldpeak, sex, cp, fbs, restecg, exang, slope, ca, thal`."
)
