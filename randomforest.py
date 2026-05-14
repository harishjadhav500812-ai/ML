# =========================================================
# EXPERIMENT 5
# RANDOM FOREST FOR EMPLOYEE ATTRITION PREDICTION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Random Forest Classification model to predict
# whether an employee will leave the company based on
# features such as salary, job satisfaction,
# working hours, and years at company using a
# synthetically generated real-world dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

# numpy -> used for numerical operations
import numpy as np

# pandas -> used for dataset handling
import pandas as pd

# matplotlib -> used for plotting graphs
import matplotlib.pyplot as plt

# train_test_split -> splits dataset into training/testing
from sklearn.model_selection import train_test_split

# RandomForestClassifier -> Random Forest algorithm
from sklearn.ensemble import RandomForestClassifier

# Evaluation metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# =========================================================
# Step 2 : Generate Realistic Employee Dataset
# =========================================================

# random seed ensures same output every run
np.random.seed(42)

# Number of records
n = 1000

# Employee salary
salary = np.random.randint(25000, 150000, n)

# Job satisfaction score
job_satisfaction = np.random.randint(1, 11, n)

# Working hours per week
working_hours = np.random.randint(30, 80, n)

# Years at company
years_at_company = np.random.randint(1, 25, n)

# =========================================================
# Step 3 : Generate Attrition Target Variable
# =========================================================

# Employees are more likely to leave if:
# - salary is low
# - satisfaction is low
# - working hours are high

attrition = (
    (
        (salary < 50000) &
        (job_satisfaction < 5)
    )
    |
    (
        working_hours > 60
    )
).astype(int)

# 1 -> Employee Leaves
# 0 -> Employee Stays

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Salary': salary,
    'Job_Satisfaction': job_satisfaction,
    'Working_Hours': working_hours,
    'Years_At_Company': years_at_company,
    'Attrition': attrition
})

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "employee_attrition_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as employee_attrition_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "employee_attrition_dataset.csv"
)

# Display first 5 rows

print("\nFirst 5 Rows of Dataset:\n")

print(data.head())

# =========================================================
# Step 7 : Check Missing Values
# =========================================================

print("\nMissing Values:\n")

print(data.isnull().sum())

# =========================================================
# Step 8 : Separate Features and Target Variable
# =========================================================

# X -> input features
# y -> target variable

X = data.drop("Attrition", axis=1)

y = data["Attrition"]

# =========================================================
# Step 9 : Split Dataset
# =========================================================

# 80% training
# 20% testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 10 : Train Random Forest Model
# =========================================================

# n_estimators -> number of decision trees

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model

model.fit(X_train, y_train)

# =========================================================
# Step 11 : Predict Employee Attrition
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# Step 12 : Evaluate Model
# =========================================================

print("\nModel Evaluation:\n")

# Accuracy measures percentage
# of correct predictions

print("Accuracy =",
      accuracy_score(y_test, y_pred))

# =========================================================
# Step 13 : Graph 1
# Feature Importance
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows which features contribute most
# to prediction.

# Higher bar -> more important feature

feature_importance = model.feature_importances_

feature_names = X.columns

plt.figure(figsize=(8,5))

plt.bar(
    feature_names,
    feature_importance
)

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.title("Feature Importance in Random Forest")

plt.grid()

plt.show()

# =========================================================
# Step 14 : Graph 2
# Confusion Matrix
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows correct and incorrect predictions.

# Top-left -> Correct Employee Stay
# Bottom-right -> Correct Employee Leave

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Stay',
        'Leave'
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================