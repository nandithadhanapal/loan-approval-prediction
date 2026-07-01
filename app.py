import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")

st.title("🏦 Loan Approval Prediction")

dependents = st.number_input("Number of Dependents", 0, 10, 0)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

income = st.number_input("Annual Income", min_value=0)

loan = st.number_input("Loan Amount", min_value=0)

cibil = st.slider("CIBIL Score", 300, 900, 750)

# Encoding
education = 0 if education == "Graduate" else 1
self_employed = 0 if self_employed == "No" else 1

if st.button("Predict"):

    data = np.array([[dependents,
                      education,
                      self_employed,
                      income,
                      loan,
                      cibil]])

    data = scaler.transform(data)

    prediction = model.predict(data)
st.write("Raw Prediction:", prediction[0])

if prediction[0] == 0:
    st.success("✅ Loan Approved")
else:
    st.error("❌ Loan Rejected")