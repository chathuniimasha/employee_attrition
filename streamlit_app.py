import streamlit as st
import pandas as pd
import joblib
import os

# --- 1. Load the Model Safely ---
@st.cache_resource
def load_model():
    """
    Loads the pre-trained scikit-learn pipeline.
    Ensures the model is cached for better performance.
    """
    model_path = 'employee_attrition_model.joblib'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        st.error(f"Model file '{model_path}' not found. Please ensure it is in the same directory.")
        return None

loaded_model = load_model()

# --- 2. Application Title ---
st.title("📊 Employee Attrition Prediction App")
st.write("Enter employee details below to predict the likelihood of them leaving the company.")

# --- 3. User Input Widgets ---
# Data derived from notebook analysis
st.sidebar.header("Employee Details")

# Categorical Inputs
education = st.sidebar.selectbox("Education Level", ["Bachelors", "Masters", "PHD"])
city = st.sidebar.selectbox("City", ["Bangalore", "Pune", "New Delhi"])
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
ever_benched = st.sidebar.selectbox("Ever Benched?", ["No", "Yes"])

# Numerical Inputs
joining_year = st.sidebar.number_input("Joining Year", min_value=2012, max_value=2018, value=2015)
payment_tier = st.sidebar.selectbox("Payment Tier", [1, 2, 3], index=2)
age = st.sidebar.slider("Age", min_value=22, max_value=41, value=30)
experience = st.sidebar.number_input("Experience in Current Domain (Years)", min_value=0, max_value=7, value=3)

# --- 4. Prediction Logic ---
if st.button("Predict"):
    if loaded_model is not None:
        # 5. Collect inputs into a DataFrame
        input_data = pd.DataFrame({
            'Education': [education],
            'JoiningYear': [joining_year],
            'City': [city],
            'PaymentTier': [payment_tier],
            'Age': [age],
            'Gender': [gender],
            'EverBenched': [ever_benched],
            'ExperienceInCurrentDomain': [experience]
        })

        # Make Prediction
        prediction = loaded_model.predict(input_data)[0]
        probabilities = loaded_model.predict_proba(input_data)[0]
        
        # 6. Interpret and Display Results
        st.divider()
        leave_probability = probabilities[1] * 100
        
        if prediction == 1:
            st.error(f"### Outcome: The model predicts the employee will **LEAVE**.")
        else:
            st.success(f"### Outcome: The model predicts the employee will **STAY**.")
            
        st.info(f"**Confidence (Probability of Leaving):** {leave_probability:.2f}%")
    else:
        st.warning("Prediction could not be made because the model failed to load.")

# 7. Footnote
st.caption("Developed based on the Employee Attrition Classification Model.")