from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction Demo", page_icon="🫀")
st.title("Machine Learning Based Heart Disease Prediction")
st.warning("Educational demonstration only. NOT a medical diagnosis; do not use for treatment or health decisions.")
model_path = Path(__file__).parent / "models/heart_disease_pipeline.joblib"
if not model_path.exists():
    st.error("Model not found. Run py src\\train_model.py after downloading the dataset.")
    st.stop()
model = joblib.load(model_path)
st.caption("Enter values using the dataset's coded categories.")
with st.form("prediction"):
    a,b = st.columns(2)
    with a:
        age=st.number_input("Age",1,120,50)
        sex=st.selectbox("Sex code", [0,1])
        cp=st.selectbox("Chest pain type (cp)",[1,2,3,4])
        trestbps=st.number_input("Resting blood pressure",50,250,130)
        chol=st.number_input("Cholesterol",50,700,240)
        fbs=st.selectbox("Fasting blood sugar >120 (fbs)",[0,1])
        restecg=st.selectbox("Resting ECG (restecg)",[0,1,2])
    with b:
        thalach=st.number_input("Maximum heart rate (thalach)",50,250,150)
        exang=st.selectbox("Exercise-induced angina (exang)",[0,1])
        oldpeak=st.number_input("Oldpeak",0.0,10.0,1.0,0.1)
        slope=st.selectbox("Slope",[1,2,3])
        ca=st.selectbox("Major vessels (ca)",[0,1,2,3])
        thal=st.selectbox("Thal category",[3,6,7])
    go=st.form_submit_button("Run prediction demonstration")
if go:
    x=pd.DataFrame([{"age":age,"sex":sex,"cp":cp,"trestbps":trestbps,"chol":chol,"fbs":fbs,"restecg":restecg,
      "thalach":thalach,"exang":exang,"oldpeak":oldpeak,"slope":slope,"ca":ca,"thal":thal}])
    label=int(model.predict(x)[0]); probability=float(model.predict_proba(x)[0,1])
    st.subheader("Model output")
    st.write("Predicted dataset class:", "Presence class (1)" if label else "Absence class (0)")
    st.write(f"Model probability for class 1: {probability:.1%}")
    st.caption("This is a model output, not an individual's clinical risk.")
