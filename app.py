import streamlit as st
import pandas as pd
import pickle
import numpy as np

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Fraud Detection System")
st.markdown("Real-time transaction fraud prediction using Machine Learning")

# -----------------------------
# Load Models & Preprocessors
# -----------------------------
@st.cache_resource
def load_artifacts():
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)
    with open("logistic_model.pkl", "rb") as f:
        logistic_model = pickle.load(f)
    with open("random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)
    return scaler, label_encoders, logistic_model, rf_model

scaler, label_encoders, logistic_model, rf_model = load_artifacts()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("⚙️ Model Settings")
model_choice = st.sidebar.radio("Select Model", ("Logistic Regression", "Random Forest"))
st.sidebar.markdown("---")
st.sidebar.info("Enter transaction details or use the example buttons below.")

# -----------------------------
# Example Buttons
# -----------------------------
st.subheader("📝 Enter Transaction Details")

if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

def fill_example(example_type):
    if example_type == "Legitimate":
        st.session_state.transaction_amount = 200
        st.session_state.transaction_time = 14
        st.session_state.user_age = 30
        st.session_state.avg_transaction_amount = 210
        st.session_state.previous_fraud_count = 0
        st.session_state.merchant_category = label_encoders["merchant_category"].classes_[0]
        st.session_state.transaction_type = label_encoders["transaction_type"].classes_[0]
        st.session_state.user_region = label_encoders["user_region"].classes_[0]
        st.session_state.card_type = label_encoders["card_type"].classes_[0]
    elif example_type == "Fraudulent":
        st.session_state.transaction_amount = 5500
        st.session_state.transaction_time = 3
        st.session_state.user_age = 28
        st.session_state.avg_transaction_amount = 250
        st.session_state.previous_fraud_count = 4
        st.session_state.merchant_category = "Electronics" if "Electronics" in label_encoders["merchant_category"].classes_ else label_encoders["merchant_category"].classes_[0]
        st.session_state.transaction_type = "Online Cash Withdrawal" if "Online Cash Withdrawal" in label_encoders["transaction_type"].classes_ else label_encoders["transaction_type"].classes_[0]
        st.session_state.user_region = "Region Z" if "Region Z" in label_encoders["user_region"].classes_ else label_encoders["user_region"].classes_[0]
        st.session_state.card_type = "Credit" if "Credit" in label_encoders["card_type"].classes_ else label_encoders["card_type"].classes_[0]
    st.session_state.reset_counter += 1

col_ex1, col_ex2 = st.columns(2)
with col_ex1:
    st.button("Fill Example: Legitimate", on_click=fill_example, args=("Legitimate",))
with col_ex2:
    st.button("Fill Example: Fraudulent", on_click=fill_example, args=("Fraudulent",))

# -----------------------------
# Input Form
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    transaction_amount = st.number_input("Transaction Amount", min_value=0.0, key="transaction_amount")
    transaction_time = st.slider("Transaction Hour", 0, 23, 12, key="transaction_time")
    user_age = st.number_input("User Age", min_value=18, max_value=100, key="user_age")

with col2:
    avg_transaction_amount = st.number_input("Average Transaction Amount", min_value=0.0, key="avg_transaction_amount")
    previous_fraud_count = st.number_input("Previous Fraud Count", min_value=0, key="previous_fraud_count")

merchant_category = st.selectbox("Merchant Category", label_encoders["merchant_category"].classes_, key="merchant_category")
transaction_type = st.selectbox("Transaction Type", label_encoders["transaction_type"].classes_, key="transaction_type")
user_region = st.selectbox("User Region", label_encoders["user_region"].classes_, key="user_region")
card_type = st.selectbox("Card Type", label_encoders["card_type"].classes_, key="card_type")

# -----------------------------
# Reset Button
# -----------------------------
if st.button("🔄 Reset Form"):
    st.session_state.reset_counter += 1
    for key in ["transaction_amount","transaction_time","user_age","avg_transaction_amount",
                "previous_fraud_count","merchant_category","transaction_type","user_region","card_type"]:
        st.session_state[key] = 0 if "amount" in key or "count" in key or key=="user_age" else label_encoders[key.split('_')[0]].classes_[0]
    st.experimental_rerun()

# -----------------------------
# Predict Button
# -----------------------------
if st.button("🚨 Check Fraud"):

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "transaction_amount": transaction_amount,
        "transaction_time": transaction_time,
        "merchant_category": merchant_category,
        "transaction_type": transaction_type,
        "user_age": user_age,
        "user_region": user_region,
        "card_type": card_type,
        "previous_fraud_count": previous_fraud_count,
        "avg_transaction_amount": avg_transaction_amount
    }])

    # Encode categorical features
    for col in ["merchant_category", "transaction_type", "user_region", "card_type"]:
        input_data[col] = label_encoders[col].transform(input_data[col])

    # Scale numeric features safely
    numeric_cols = scaler.feature_names_in_
    input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

    # Ensure column order matches training
    model_cols = ["transaction_amount", "transaction_time", "merchant_category",
                  "transaction_type", "user_age", "user_region", "card_type",
                  "previous_fraud_count", "avg_transaction_amount"]
    input_data = input_data[model_cols]

    # Select model
    model = logistic_model if model_choice == "Logistic Regression" else rf_model

    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # -----------------------------
    # Display Result
    # -----------------------------
    st.markdown("---")
    st.subheader("📊 Prediction Result")

    # Color-coded gauge for probability
    if probability < 0.3:
        color = "green"
    elif probability < 0.6:
        color = "orange"
    else:
        color = "red"

    # Risk badge
    if prediction == 1:
        st.markdown(f"<h3 style='color:red'>🚨 Fraudulent Transaction Detected!</h3>", unsafe_allow_html=True)
    else:
        st.markdown(f"<h3 style='color:green'>✅ Legitimate Transaction</h3>", unsafe_allow_html=True)

    st.text("Fraud Probability")
    st.progress(float(probability))
    st.markdown(f"**Fraud Probability:** <span style='color:{color}'>{probability:.2f}</span>", unsafe_allow_html=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Developed by Subhashita Jagtap")
