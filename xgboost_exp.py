# =========================================================
# EXPERIMENT 6
# XGBOOST FOR CREDIT CARD FRAUD DETECTION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop an XGBoost Classification model to detect
# fraudulent credit card transactions based on
# transaction amount, transaction time,
# merchant rating, and transaction location score
# using a synthetically generated real-world dataset.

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

# Evaluation metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# XGBoost Classifier
from xgboost import XGBClassifier

# =========================================================
# Step 2 : Generate Realistic Transaction Dataset
# =========================================================

# random seed ensures same output every run
np.random.seed(42)

# Number of records
n = 1000

# Transaction amount in dollars
transaction_amount = np.random.randint(10, 5000, n)

# Transaction hour (0 to 23)
transaction_hour = np.random.randint(0, 24, n)

# Merchant rating (1 to 10)
merchant_rating = np.random.randint(1, 11, n)

# Location trust score (1 to 100)
location_score = np.random.randint(1, 101, n)

# =========================================================
# Step 3 : Generate Fraud Target Variable
# =========================================================

# Fraud likely if:
# - transaction amount very high
# - merchant rating low
# - suspicious location
# - late-night transactions

fraud = (
    (
        (transaction_amount > 3000) &
        (merchant_rating < 4)
    )
    |
    (
        (location_score < 30) &
        (transaction_hour > 22)
    )
).astype(int)

# 1 -> Fraud
# 0 -> Genuine

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Transaction_Amount': transaction_amount,
    'Transaction_Hour': transaction_hour,
    'Merchant_Rating': merchant_rating,
    'Location_Score': location_score,
    'Fraud': fraud
})

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "fraud_detection_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as fraud_detection_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "fraud_detection_dataset.csv"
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

X = data.drop("Fraud", axis=1)

y = data["Fraud"]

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
# Step 10 : Train XGBoost Model
# =========================================================

# n_estimators -> number of boosting trees
# learning_rate -> controls learning speed

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
    eval_metric='logloss'
)

# Train model

model.fit(X_train, y_train)

# =========================================================
# Step 11 : Predict Fraud Transactions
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
# Shows most important features used
# for fraud detection.

# Higher value -> more important feature

feature_importance = model.feature_importances_

feature_names = X.columns

plt.figure(figsize=(8,5))

plt.bar(
    feature_names,
    feature_importance
)

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.title("Feature Importance in XGBoost")

plt.grid()

plt.show()

# =========================================================
# Step 14 : Graph 2
# Confusion Matrix
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows correct and incorrect predictions.

# Top-left -> Correct Genuine Transactions
# Bottom-right -> Correct Fraud Detection

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Genuine',
        'Fraud'
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================