import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Create a dummy dataset mimicking a standard Loan Prediction schema
# (Replace this block with pd.read_csv('your_data.csv') if you have a dataset)
np.random.seed(42)
data_size = 1000
data = pd.DataFrame({
    'Gender': np.random.choice(['Male', 'Female'], data_size),
    'Married': np.random.choice(['Yes', 'No'], data_size),
    'ApplicantIncome': np.random.randint(2000, 10000, data_size),
    'CoapplicantIncome': np.random.randint(0, 5000, data_size),
    'LoanAmount': np.random.randint(50, 500, data_size),
    'Credit_History': np.random.choice([1.0, 0.0], data_size, p=[0.8, 0.2]),
    'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], data_size),
    'Loan_Status': np.random.choice([1, 0], data_size, p=[0.7, 0.3]) # 1: Approved, 0: Rejected
})

# 2. Separate Features and Target
X = data.drop(columns=['Loan_Status'])
y = data['Loan_Status']

# 3. Handle Categorical Features via Map/Encoding for HistGradientBoosting
# HistGradientBoosting handles ordinally encoded integers well natively.
X['Gender'] = X['Gender'].map({'Male': 0, 'Female': 1})
X['Married'] = X['Married'].map({'No': 0, 'Yes': 1})
X['Property_Area'] = X['Property_Area'].map({'Rural': 0, 'Semiurban': 1, 'Urban': 2})

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Initialize and Train the Gradient Boosting Model
# We explicitly declare which feature indices are categorical
categorical_idx = [0, 1, 5, 6]  # Gender, Married, Credit_History, Property_Area
model = HistGradientBoostingClassifier(categorical_features=categorical_idx, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate Model
predictions = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, predictions))

# 7. Save the trained model for the web application
joblib.dump(model, 'loan_gb_model.pkl')
print("Model saved successfully as 'loan_gb_model.pkl'")