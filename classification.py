# =========================================================
# EXPERIMENT
# LOGISTIC REGRESSION FOR DIABETES CLASSIFICATION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Logistic Regression Classification model
# to predict whether a patient has diabetes based on
# features such as glucose level, BMI,
# blood pressure, and age using a synthetically
# generated real-world dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# =========================================================
# Step 2 : Generate Realistic Diabetes Dataset
# =========================================================

np.random.seed(42)

# Number of patients
n = 1000

# ---------------------------------------------------------
# Non-Diabetic Patients
# ---------------------------------------------------------

glucose_low = np.random.normal(105, 15, 500)

bmi_low = np.random.normal(24, 4, 500)

bp_low = np.random.normal(78, 10, 500)

age_low = np.random.normal(35, 10, 500)

label_low = np.zeros(500)

# ---------------------------------------------------------
# Diabetic Patients
# ---------------------------------------------------------

glucose_high = np.random.normal(145, 18, 500)

bmi_high = np.random.normal(30, 5, 500)

bp_high = np.random.normal(90, 12, 500)

age_high = np.random.normal(48, 12, 500)

label_high = np.ones(500)

# =========================================================
# Step 3 : Combine Dataset
# =========================================================

glucose = np.concatenate([
    glucose_low,
    glucose_high
])

bmi = np.concatenate([
    bmi_low,
    bmi_high
])

blood_pressure = np.concatenate([
    bp_low,
    bp_high
])

age = np.concatenate([
    age_low,
    age_high
])

diabetes = np.concatenate([
    label_low,
    label_high
])

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Glucose': glucose,
    'BMI': bmi,
    'Blood_Pressure': blood_pressure,
    'Age': age,
    'Diabetes': diabetes
})

dataset['Diabetes'] = dataset[
    'Diabetes'
].astype(int)

dataset = dataset.clip(lower=0)

dataset = dataset.round(2)

# =========================================================
# Step 5 : Save Dataset
# =========================================================

dataset.to_csv(
    "diabetes_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

# =========================================================
# Step 6 : Read Dataset
# =========================================================

data = pd.read_csv(
    "diabetes_dataset.csv"
)

print("\nFirst 5 Rows:\n")

print(data.head())

# =========================================================
# Step 7 : Check Missing Values
# =========================================================

print("\nMissing Values:\n")

print(data.isnull().sum())

# =========================================================
# Step 8 : Separate Features and Target
# =========================================================

X = data.drop("Diabetes", axis=1)

y = data["Diabetes"]

# =========================================================
# Step 9 : Feature Scaling
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# Step 10 : Split Dataset
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 11 : Train Model
# =========================================================

model = LogisticRegression()

model.fit(X_train, y_train)

# =========================================================
# Step 12 : Predict Test Data
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# Step 13 : Accuracy
# =========================================================

print("\nAccuracy =",
      accuracy_score(y_test, y_pred))

# =========================================================
# Step 14 : Predict New Patient
# =========================================================

# [Glucose, BMI, Blood Pressure, Age]

new_patient = [[130, 28, 85, 45]]

# Scale patient data

new_patient_scaled = scaler.transform(
    new_patient
)

# Predict

prediction = model.predict(
    new_patient_scaled
)

# =========================================================
# Step 15 : Prediction Result
# =========================================================

if prediction[0] == 1:

    print("\nPrediction : Diabetic Patient")

else:

    print("\nPrediction : Non-Diabetic Patient")

# =========================================================
# Step 16 : Graph 1
# Classification Distribution
# =========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    data['Glucose'],
    data['BMI'],
    c=y,
    cmap='coolwarm'
)

plt.xlabel("Glucose Level")

plt.ylabel("BMI")

plt.title("Diabetes Classification Distribution")

plt.grid()

plt.show()

# =========================================================
# Step 17 : Graph 2
# Confusion Matrix
# =========================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Non-Diabetic',
        'Diabetic'
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================