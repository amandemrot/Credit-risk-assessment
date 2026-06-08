import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# 1. Ensure the directory exists (this fixes our Power BI folder issue)
output_dir = 'Data/processed'
os.makedirs(output_dir, exist_ok=True)

# 2. Load the raw dataset
print("Loading raw dataset...")
df = pd.read_csv('Data/raw/credit_risk_dataset.csv')

# 3. Clean Outliers
print("Cleaning outliers...")
df_clean = df[df['person_age'] < 100]
df_clean = df_clean[df_clean['person_emp_length'] < 60]

# 4. Handle Missing Values
print("Imputing missing values...")
emp_median = df_clean['person_emp_length'].median()
df_clean['person_emp_length'] = df_clean['person_emp_length'].fillna(emp_median)
df_clean['loan_int_rate'] = df_clean.groupby('loan_grade')['loan_int_rate'].transform(lambda x: x.fillna(x.median()))

# 5. Categorical Mapping & Encoding
print("Encoding categorical variables...")
grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
df_clean['loan_grade'] = df_clean['loan_grade'].map(grade_map)

default_map = {'Y': 1, 'N': 0}
df_clean['cb_person_default_on_file'] = df_clean['cb_person_default_on_file'].map(default_map)

df_encoded = pd.get_dummies(df_clean, columns=['person_home_ownership', 'loan_intent'], drop_first=True)
bool_cols = df_encoded.select_dtypes(include='bool').columns
df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

# 6. Fit Scaler and Model
print("Fitting Random Forest Model for predictions...")
X = df_encoded.drop(columns=['loan_status'])
y = df_encoded['loan_status']

continuous_cols = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length']
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[continuous_cols] = scaler.fit_transform(X[continuous_cols])

# Train final classifier
rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
rf_model.fit(X_scaled, y)

# 7. Generate predicted default probabilities for Power BI
print("Generating predicted default probabilities...")
df_clean['predicted_default_probability'] = (rf_model.predict_proba(X_scaled)[:, 1] * 100).round(2)

# 8. Export Master predictions CSV
output_file = os.path.join(output_dir, 'cleaned_credit_risk_predictions.csv')
df_clean.to_csv(output_file, index=False)

print(f"\nSUCCESS: Master dataset saved successfully to: '{output_file}'!")
print(f"Final file shape: {df_clean.shape}")