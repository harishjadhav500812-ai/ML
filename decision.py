# =========================================================
# EXPERIMENT 2
# DECISION TREE CLASSIFICATION FOR LOAN APPROVAL
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Decision Tree Classification model to predict
# whether a customer's loan application will be approved
# or rejected based on features such as income,
# age, credit score, loan amount, and employment years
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

# train_test_split -> splits dataset into training and testing
from sklearn.model_selection import train_test_split

# DecisionTreeClassifier -> Decision Tree algorithm
from sklearn.tree import DecisionTreeClassifier

# plot_tree -> used to visualize decision tree
from sklearn.tree import plot_tree

# Evaluation metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# =========================================================
# Step 2 : Generate Realistic Loan Dataset
# =========================================================

# random seed ensures same dataset every run
np.random.seed(42)

# Number of records
n = 1000

# Generate realistic features

# Customer annual income
income = np.random.randint(20000, 150000, n)

# Customer age
age = np.random.randint(21, 60, n)

# Credit score
credit_score = np.random.randint(300, 900, n)

# Loan amount requested
loan_amount = np.random.randint(5000, 50000, n)

# Employment experience in years
employment_years = np.random.randint(0, 30, n)

# =========================================================
# Step 3 : Generate Loan Approval Target
# =========================================================

# Logic for loan approval

# Approved if:
# - income is high
# - credit score is good
# - loan amount is manageable

loan_approval = (
    (income > 50000) &
    (credit_score > 600) &
    (loan_amount < income * 0.5)
).astype(int)

# 1 -> Approved
# 0 -> Rejected

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Income': income,
    'Age': age,
    'Credit_Score': credit_score,
    'Loan_Amount': loan_amount,
    'Employment_Years': employment_years,
    'Loan_Approval': loan_approval
})

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv("loan_dataset.csv", index=False)

print("\nDataset generated successfully.")

print("CSV file saved as loan_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv("loan_dataset.csv")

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

X = data.drop("Loan_Approval", axis=1)

y = data["Loan_Approval"]

# =========================================================
# Step 9 : Split Dataset
# =========================================================

# 80% training data
# 20% testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 10 : Train Decision Tree Model
# =========================================================

model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

# fit() trains the model

model.fit(X_train, y_train)

# =========================================================
# Step 11 : Predict Loan Approval
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# Step 12 : Evaluate Model
# =========================================================

print("\nModel Evaluation:\n")

# Accuracy:
# measures percentage of correct predictions

print("Accuracy =",
      accuracy_score(y_test, y_pred))

# =========================================================
# Step 13 : Graph 1
# Decision Tree Visualization
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows how decision tree makes decisions.

# Each node contains:
# - splitting condition
# - gini impurity
# - samples
# - class prediction

plt.figure(figsize=(18,10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Rejected', 'Approved'],
    filled=True
)

plt.title("Decision Tree Visualization")

plt.show()

# =========================================================
# Step 14 : Graph 2
# Confusion Matrix
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows correct and incorrect predictions.

# Top-left  -> Correct Rejections
# Bottom-right -> Correct Approvals
# Other cells -> Wrong predictions

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Rejected', 'Approved']
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================