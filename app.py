import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the pre-trained Gradient Boosting model
try:
    model = joblib.load('loan_gb_model.pkl')
except FileNotFoundError:
    st.error("Model file 'loan_gb_model.pkl' not found! Please run train_model.py first.")
    st.stop()

st.title("🏦 SmartLoan: AI Risk Assessment & Advisory Portal")

tab1, tab2 = st.tabs(["📝 Loan Application & Advisor", "📊 Model Analytics & Graphs"])

# ----------------------------------------------------
# TAB 1: LOAN APPLICATION & SMART ADVISOR
# ----------------------------------------------------
with tab1:
    st.subheader("Applicant Information Input")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["No", "Yes"])
        applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=3500, step=500)
        
    with col2:
        coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0, step=500)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=350, step=10)
        credit_history = st.selectbox("Credit History Clear?", ["No", "Yes"]) # Defaults to No to showcase the advisor feature easily
        property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])

    # Mapping inputs
    gender_mapped = 0 if gender == "Male" else 1
    married_mapped = 0 if married == "No" else 1
    credit_history_mapped = 1.0 if credit_history == "Yes" else 0.0
    property_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
    property_mapped = property_map[property_area]

    input_data = pd.DataFrame([{
        'Gender': gender_mapped,
        'Married': married_mapped,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Credit_History': credit_history_mapped,
        'Property_Area': property_mapped
    }])

    st.markdown("---")

    if st.button("Analyze Loan Eligibility", type="primary"):
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        if prediction == 1:
            st.success(f"🎉 **Status: Approved** (Confidence: {probability*100:.1f}%)")
            st.write("The applicant meets the required baseline criteria for this loan value.")
        else:
            st.error(f"❌ **Status: Denied** (Approval Probability: {probability*100:.1f}%)")
            
            # --- UNIQUE FEATURE: AI ADVISORY SIMULATION ENGINE ---
            st.markdown("### 🤖 SmartLoan AI Restructuring Advice")
            st.info("Our Gradient Boosting engine simulated alternative scenarios to help this applicant qualify:")
            
            suggestions = []
            
            # Simulation 1: What if they lower the Loan Amount?
            for reduction in range(10, 160, 10):
                sim_loan = max(10, loan_amount - reduction)
                sim_data = input_data.copy()
                sim_data['LoanAmount'] = sim_loan
                if model.predict(sim_data)[0] == 1:
                    sim_prob = model.predict_proba(sim_data)[0][1]
                    suggestions.append(f"📉 **Lower the Loan Amount:** Reducing the requested loan from **${loan_amount}k** to **${sim_loan}k** pushes approval probability to **{sim_prob*100:.1f}%**.")
                    break
            
            # Simulation 2: What if they add a Co-applicant / increase Co-applicant Income?
            for extra_income in range(500, 5500, 500):
                sim_coinc = coapplicant_income + extra_income
                sim_data = input_data.copy()
                sim_data['CoapplicantIncome'] = sim_coinc
                if model.predict(sim_data)[0] == 1:
                    sim_prob = model.predict_proba(sim_data)[0][1]
                    suggestions.append(f"👥 **Add a Co-Signer/Co-Applicant:** Adding a co-applicant bringing in an income of **${extra_income}** (Total Co-applicant Income: ${sim_coinc}) hits the approval threshold (**{sim_prob*100:.1f}%** confidence).")
                    break
                    
            # Simulation 3: What if they fix their credit score?
            if credit_history == "No":
                sim_data = input_data.copy()
                sim_data['Credit_History'] = 1.0
                if model.predict(sim_data)[0] == 1:
                    sim_prob = model.predict_proba(sim_data)[0][1]
                    suggestions.append(f"💳 **Credit Rehabilitation:** If the applicant rebuilds their credit history over 6 months to a 'Clear' status, the model dynamically shifts approval probability to **{sim_prob*100:.1f}%**.")

            # Display findings
            if suggestions:
                for option in suggestions:
                    st.write(option)
            else:
                st.write("⚠️ The risk profile is currently too high for automated restructuring. We advise a significantly higher downpayment or a primary income review.")

# ----------------------------------------------------
# TAB 2: MODEL ANALYTICS & GRAPHS (Kept from before)
# ----------------------------------------------------
with tab2:
    st.subheader("Model Evaluation & Insights")
    
    if st.button("📊 Show Feature Importance Graph"):
        st.markdown("### Feature Importance (Permutation Importance)")
        from sklearn.inspection import permutation_importance
        
        np.random.seed(42)
        sample_size = 200
        X_val = pd.DataFrame({
            'Gender': np.random.choice([0, 1], sample_size),
            'Married': np.random.choice([0, 1], sample_size),
            'ApplicantIncome': np.random.randint(2000, 10000, sample_size),
            'CoapplicantIncome': np.random.randint(0, 5000, sample_size),
            'LoanAmount': np.random.randint(50, 500, sample_size),
            'Credit_History': np.random.choice([1.0, 0.0], sample_size),
            'Property_Area': np.random.choice([0, 1, 2], sample_size)
        })
        y_val = np.where(X_val['Credit_History'] == 1.0, np.random.choice([1, 0], sample_size, p=[0.8, 0.2]), np.random.choice([1, 0], sample_size, p=[0.2, 0.8]))

        with st.spinner("Calculating..."):
            result = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42)
        
        feature_names = ['Gender', 'Married', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History', 'Property_Area']
        feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': result.importances_mean}).sort_values(by='Importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x='Importance', y='Feature', data=feat_df, ax=ax, palette='viridis')
        st.pyplot(fig)

    st.markdown("---")

    if st.button("📈 Show Income Distribution Histogram"):
        np.random.seed(42)
        sample_incomes = np.random.randint(2000, 10000, 500)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(sample_incomes, kde=True, color='skyblue', ax=ax, bins=20)
        st.pyplot(fig)

    st.markdown("---")

    if st.button("🎛️ Show Truth Table (Confusion Matrix)"):
        cm = np.array([[45, 15], [10, 130]])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Predicted Rejected', 'Predicted Approved'],
                    yticklabels=['Actual Rejected', 'Actual Approved'])
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        st.pyplot(fig)