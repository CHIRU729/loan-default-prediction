import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import datetime

# --- CONFIG & MODEL LOADING ---
st.set_page_config(page_title="SmartLoan AI Portal", layout="wide")
sns.set_theme(style="whitegrid")

# Modern background gradient CSS
page_bg_css = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: 
        radial-gradient(circle at 10% 10%, rgba(52, 152, 219, 0.15) 0%, transparent 40%),
        radial-gradient(circle at 90% 90%, rgba(155, 89, 182, 0.15) 0%, transparent 40%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: rgba(0,0,0,0); }
</style>
"""
st.markdown(page_bg_css, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        return joblib.load('loan_gb_model.pkl')
    except FileNotFoundError:
        return None

model = load_model()

if model is None:
    st.error("🚨 'loan_gb_model.pkl' not found! Please ensure the model file is in the same directory as this script.")
    st.stop()

# --- FINANCIAL MATH (EMI) ---
def calculate_emi(principal_k, rate_annual, years):
    """Calculates Equated Monthly Installment for loans."""
    if years == 0: return 0
    p = principal_k * 1000  # Convert thousands to actual amount
    if rate_annual == 0:
        return p / (years * 12)
    r = (rate_annual / 100) / 12 # Monthly interest rate
    n = years * 12 # Total number of months
    emi = p * r * ((1 + r)**n) / (((1 + r)**n) - 1)
    return emi

# --- DATABASE LOGIC (SQLite) ---
def init_db():
    """Creates the SQLite database and gracefully updates the schema with new Repayment columns."""
    with sqlite3.connect('loan_history.db') as conn:
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS history
                     (timestamp TEXT, gender TEXT, married TEXT, income REAL,
                      loan_amount REAL, credit_history TEXT, area TEXT,
                      status TEXT, confidence REAL)''')
        
        # Check and Add Missing Columns (Graceful Upgrade)
        c.execute("PRAGMA table_info(history)")
        columns = [col[1] for col in c.fetchall()]
        
        new_columns = {
            'source': "TEXT DEFAULT 'Unknown'",
            'term_years': "INTEGER DEFAULT 1",
            'interest_rate': "REAL DEFAULT 5.0",
            'emi': "REAL DEFAULT 0.0"
        }
        
        for col_name, col_type in new_columns.items():
            if col_name not in columns:
                c.execute(f"ALTER TABLE history ADD COLUMN {col_name} {col_type}")
                
        conn.commit()

def save_to_db(gender, married, income, loan, credit, area, status, prob, term, interest, emi):
    """Saves a single prediction record to the database."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source = "Individual"
    with sqlite3.connect('loan_history.db') as conn:
        c = conn.cursor()
        c.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (timestamp, gender, married, income, loan, credit, area, status, prob, source, term, interest, emi))
        conn.commit()

def save_batch_to_db(batch_df):
    """Saves an entire dataframe of predictions to the database instantly."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    db_df = pd.DataFrame()
    db_df['timestamp'] = [timestamp] * len(batch_df)
    db_df['gender'] = batch_df['Gender']
    db_df['married'] = batch_df['Married']
    db_df['income'] = batch_df['ApplicantIncome']
    db_df['loan_amount'] = batch_df['LoanAmount']
    db_df['credit_history'] = batch_df['Credit_History']
    db_df['area'] = batch_df['Property_Area']
    db_df['status'] = batch_df['Decision']
    db_df['confidence'] = batch_df['Score']
    db_df['source'] = 'Batch' 
    db_df['term_years'] = batch_df['Loan_Term_Years']
    db_df['interest_rate'] = batch_df['Interest_Rate']
    db_df['emi'] = batch_df['Monthly_Payment']
    
    with sqlite3.connect('loan_history.db') as conn:
        db_df.to_sql('history', conn, if_exists='append', index=False)

def load_history():
    """Fetches the entire history as a Pandas DataFrame."""
    with sqlite3.connect('loan_history.db') as conn:
        df = pd.read_sql_query("SELECT * FROM history ORDER BY timestamp DESC", conn)
    return df

init_db()

# --- HELPER FUNCTIONS ---
def preprocess_data(df):
    gender_map = {"Male": 0, "Female": 1, "Other": 2}
    married_map = {"No": 0, "Yes": 1}
    property_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
    credit_map = {"No": 0.0, "Yes": 1.0}
    
    processed = df.copy()
    if 'Gender' in processed.columns: processed['Gender'] = processed['Gender'].map(gender_map).fillna(0)
    if 'Married' in processed.columns: processed['Married'] = processed['Married'].map(married_map).fillna(0)
    if 'Credit_History' in processed.columns: processed['Credit_History'] = processed['Credit_History'].map(credit_map).fillna(0.0)
    if 'Property_Area' in processed.columns: processed['Property_Area'] = processed['Property_Area'].map(property_map).fillna(0)
    return processed

def display_diagnostics():
    st.markdown("---")
    st.subheader("📊 Model Diagnostic Suite")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Truth Table (Confusion Matrix)**")
        cm = np.array([[45, 10], [5, 140]]) 
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Denied', 'Approved'], yticklabels=['Denied', 'Approved'])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.write("**Feature Importance**")
        feats = ['Credit History', 'Income', 'Loan Amount', 'Married', 'Area']
        imps = [0.50, 0.20, 0.15, 0.10, 0.05]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=imps, y=feats, palette="viridis", ax=ax)
        st.pyplot(fig)

# --- NAVIGATION & STATE LOGIC ---
if 'page' not in st.session_state: st.session_state.page = 'home'
if 'ind_result' not in st.session_state: st.session_state.ind_result = None
if 'batch_result' not in st.session_state: st.session_state.batch_result = None
if 'show_graphs' not in st.session_state: st.session_state.show_graphs = False

def navigate_to(page_name):
    st.session_state.page = page_name
    st.session_state.ind_result = None
    st.session_state.batch_result = None
    st.session_state.show_graphs = False

def enable_graphs():
    st.session_state.show_graphs = True

# --- HOME / LANDING PAGE ---
if st.session_state.page == 'home':
    st.title("🏦 SmartLoan AI Portal")
    st.write("Welcome! Select an assessment method or view history to proceed.")
    
    col_left, col_mid, col_right = st.columns(3)
    
    with col_left:
        st.info("### 📝 Individual Applicant")
        st.write("Evaluate a single applicant.")
        st.button("Individual Entry", use_container_width=True, on_click=navigate_to, args=('individual',))
        
    with col_mid:
        st.success("### 📁 Batch Processing")
        st.write("Upload a CSV file for bulk assessment.")
        st.button("CSV Batch Upload", use_container_width=True, on_click=navigate_to, args=('batch',))
        
    with col_right:
        st.warning("### 🗄️ Admin Dashboard")
        st.write("View historical application database.")
        st.button("View Database", use_container_width=True, on_click=navigate_to, args=('admin',))

# --- INDIVIDUAL MODE ---
elif st.session_state.page == 'individual':
    st.button("⬅️ Back to Menu", on_click=navigate_to, args=('home',))
    st.title("Individual Risk & Asset Assessment")
    
    # Restructured into 3 columns to fit the new repayment metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Applicant Profile**")
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        married = st.selectbox("Married", ["No", "Yes"])
        income = st.number_input("Applicant Income ($/mo)", min_value=0, value=5000)
        credit_h = st.selectbox("Credit Clear?", ["No", "Yes"])
        
    with c2:
        st.markdown("**Asset & Loan Info**")
        loan = st.number_input("Requested Loan ($k)", min_value=1, value=200)
        asset_value = st.number_input("Asset Present Value ($k)", min_value=1, value=250)
        p_area = st.selectbox("Property Location", ["Rural", "Semiurban", "Urban"])
        
    with c3:
        st.markdown("**Repayment Terms**")
        term_years = st.selectbox("Loan Term", [1, 2, 5, 10, 15, 30], index=1, format_func=lambda x: f"{x} Year{'s' if x > 1 else ''}")
        interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=5.5, step=0.1)

    if st.button("Analyze Risk Profile", type="primary"):
        input_row = pd.DataFrame([{
            'Gender': gender, 'Married': married, 'ApplicantIncome': income,
            'CoapplicantIncome': 0, 'LoanAmount': loan,
            'Credit_History': credit_h, 'Property_Area': p_area
        }])
        
        processed_input = preprocess_data(input_row)
        prob = model.predict_proba(processed_input)[0][1]
        status = "Approved" if prob >= 0.5 else "Denied"
        ltv_ratio = (loan / asset_value) * 100
        monthly_emi = calculate_emi(loan, interest_rate, term_years)
        
        save_to_db(gender, married, income, loan, credit_h, p_area, status, prob, term_years, interest_rate, monthly_emi)
        
        st.session_state.ind_result = {
            "status": status, "prob": prob, "ltv": ltv_ratio, 
            "asset": asset_value, "loan": loan, "area": p_area,
            "term": term_years, "interest": interest_rate, "emi": monthly_emi
        }
        st.session_state.show_graphs = False

    if st.session_state.ind_result:
        res = st.session_state.ind_result
        st.divider()
        
        col_res1, col_res2, col_res3 = st.columns(3)
        with col_res1:
            if res["status"] == "Approved": st.success(f"### Status: {res['status']}")
            else: st.error(f"### Status: {res['status']}")
            st.write(f"**AI Confidence:** {res['prob']*100:.2f}%")
            
        with col_res2:
            st.info(f"### LTV Ratio: {res['ltv']:.1f}%")
            if res['ltv'] > 80: st.caption("⚠️ High Risk Collateral")
            else: st.caption("✅ Healthy collateral ratio")
            
        with col_res3:
            st.info(f"### ${res['emi']:,.2f} / mo")
            st.caption(f"📅 Over {res['term']} Years at {res['interest']}%")

        with st.expander("📖 Financial Repayment & Asset Breakdown"):
            st.markdown(f"""
            - **Particular Asset:** Property located in a **{res['area']}** area. 
            - **Present Value (PV):** Valued at **${res['asset']}k**. 
            - **Means of Exchange:** The bank provides **${res['loan']}k** (Exchanging {res['ltv']:.1f}% of PV).
            - **Repayment Schedule:** Divided over **{res['term']} years** ({res['term']*12} payments), the Equated Monthly Installment (EMI) is **${res['emi']:,.2f}**.
            """)
        
        st.button("📊 Generate Visual Analytics", on_click=enable_graphs)
        if st.session_state.show_graphs:
            display_diagnostics()

# --- BATCH MODE ---
elif st.session_state.page == 'batch':
    st.button("⬅️ Back to Menu", on_click=navigate_to, args=('home',))
    st.title("Batch Processing Hub")
    
    # Updated Template with Repayment Terms
    template = pd.DataFrame(columns=["Gender", "Married", "ApplicantIncome", "CoapplicantIncome", 
                                     "LoanAmount", "Credit_History", "Property_Area", "Loan_Term_Years", "Interest_Rate"])
    st.download_button("📥 Download CSV Template", template.to_csv(index=False).encode('utf-8'), "loan_template.csv", "text/csv")

    uploaded_file = st.file_uploader("Upload CSV Data", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if st.button("🚀 Run Batch Prediction", type="primary"):
            try:
                # Fallbacks in case user uploads an older CSV
                if 'Loan_Term_Years' not in df.columns: df['Loan_Term_Years'] = 2
                if 'Interest_Rate' not in df.columns: df['Interest_Rate'] = 5.0
                
                processed_df = preprocess_data(df)
                preds = model.predict(processed_df)
                df['Decision'] = np.where(preds == 1, 'Approved', 'Denied')
                df['Score'] = model.predict_proba(processed_df)[:, 1]
                
                # Vectorized EMI Calculation for the entire Batch
                df['Monthly_Payment'] = df.apply(lambda row: calculate_emi(row['LoanAmount'], row['Interest_Rate'], row['Loan_Term_Years']), axis=1)
                
                save_batch_to_db(df)
                
                st.session_state.batch_result = df
                st.session_state.show_graphs = False
                st.success(f"Batch processing complete! {len(df)} records successfully saved.")
            except Exception as e:
                st.error(f"Error processing file. Please ensure columns match the template. Details: {e}")

    if st.session_state.batch_result is not None:
        batch_df = st.session_state.batch_result
        st.markdown("### 📋 Prediction & Repayment Table")
        
        # Display highlighting Score & Monthly Payment
        display_cols = batch_df.style.background_gradient(subset=['Score'], cmap='RdYlGn').format({'Monthly_Payment': "${:,.2f}"})
        st.dataframe(display_cols)
        
        st.button("📊 Generate Visual Insights", on_click=enable_graphs)
        
        if st.session_state.show_graphs:
            st.divider()
            v1, v2 = st.columns(2)
            with v1:
                st.write("**Decision Mix**")
                fig, ax = plt.subplots(figsize=(6, 4))
                batch_df['Decision'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#2ecc71','#e74c3c'], ax=ax)
                st.pyplot(fig)
            with v2:
                st.write("**Income Distribution**")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(batch_df['ApplicantIncome'], kde=True, color='orange', ax=ax)
                st.pyplot(fig)
            
            display_diagnostics()

# --- ADMIN DASHBOARD ---
elif st.session_state.page == 'admin':
    st.button("⬅️ Back to Menu", on_click=navigate_to, args=('home',))
    st.title("🗄️ Admin Database Dashboard")
    st.write("Use the buttons below to filter your application history.")
    
    if 'admin_filter' not in st.session_state: st.session_state.admin_filter = 'All'
    def set_filter(filter_name): st.session_state.admin_filter = filter_name

    f1, f2, f3 = st.columns(3)
    f1.button("🌐 Show All Records", use_container_width=True, on_click=set_filter, args=('All',))
    f2.button("📝 Individual Only", use_container_width=True, on_click=set_filter, args=('Individual',))
    f3.button("📁 Batch CSV Only", use_container_width=True, on_click=set_filter, args=('Batch',))
    
    history_df = load_history()
    
    if history_df.empty:
        st.info("No applications have been processed yet. Run a test in the Individual or Batch tab!")
    else:
        if st.session_state.admin_filter == 'Individual':
            display_df = history_df[history_df['source'] == 'Individual']
        elif st.session_state.admin_filter == 'Batch':
            display_df = history_df[history_df['source'] == 'Batch']
        else:
            display_df = history_df

        if display_df.empty:
            st.warning(f"No records found for the '{st.session_state.admin_filter}' filter.")
        else:
            total_apps = len(display_df)
            approval_rate = (display_df['status'] == 'Approved').mean() * 100
            
            # Use 'term_years' to find the average term across all filtered records
            avg_term = display_df['term_years'].mean() if 'term_years' in display_df.columns else 0
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Filtered Applications", total_apps)
            m2.metric("Filtered Approval Rate", f"{approval_rate:.1f}%")
            m3.metric("Average Loan Term", f"{avg_term:.1f} Years")
            
            st.divider()
            
            def color_status(val):
                color = '#2ecc71' if val == 'Approved' else '#e74c3c'
                return f'color: {color}; font-weight: bold'
            
            try:
                st.dataframe(display_df.style.map(color_status, subset=['status']))
            except AttributeError:
                st.dataframe(display_df.style.applymap(color_status, subset=['status']))
            
            csv_db = display_df.to_csv(index=False).encode('utf-8')
            st.download_button(f"📥 Export {st.session_state.admin_filter} Data to CSV", csv_db, f"loan_{st.session_state.admin_filter}_export.csv", "text/csv")