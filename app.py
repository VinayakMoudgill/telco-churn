"""
Streamlit demo - predict churn for a single customer.
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")


bundle = load_model()
model = bundle["pipeline"]

st.title("📉 Telco Customer Churn Predictor")
st.caption(f"Model: {bundle['model_name']}  •  Enter customer details and click Predict")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    st.subheader("Account")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 18.0, 120.0, 70.0, step=1.0)
    total = st.number_input("Total Charges", 0.0, 9000.0, float(round(monthly * tenure, 2)), step=10.0)

with c2:
    st.subheader("Services")
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multi = st.selectbox("Multiple Lines", ["No", "Yes"] if phone == "Yes" else ["No phone service"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    opts = ["No", "Yes"] if internet != "No" else ["No internet service"]
    security = st.selectbox("Online Security", opts)
    backup = st.selectbox("Online Backup", opts)
    protection = st.selectbox("Device Protection", opts)
    support = st.selectbox("Tech Support", opts)
    tv = st.selectbox("Streaming TV", opts)
    movies = st.selectbox("Streaming Movies", opts)

if st.button("Predict", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])
    prob = model.predict_proba(row)[0, 1]
    st.divider()
    st.metric("Churn probability", f"{prob:.1%}")
    st.progress(float(prob))
    if prob >= 0.5:
        st.error("⚠️ High risk — this customer is likely to churn. Consider a retention offer.")
    else:
        st.success("✅ Low risk — this customer is likely to stay.")
