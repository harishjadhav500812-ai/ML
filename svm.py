# =========================================================
# EXPERIMENT 3
# SUPPORT VECTOR MACHINE (SVM) FOR SCHOLARSHIP
# ELIGIBILITY CLASSIFICATION USING LINEAR DATA
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop an SVM Classification model to predict whether
# a student is eligible for a scholarship based on
# attendance percentage and exam score using a
# synthetically generated dataset.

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

# StandardScaler -> performs feature scaling
from sklearn.preprocessing import StandardScaler

# SVC -> Support Vector Machine Classifier
from sklearn.svm import SVC

# Evaluation metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# =========================================================
# Step 2 : Generate Realistic Student Dataset
# =========================================================

# random seed ensures same output every run
np.random.seed(42)

# Number of records
n = 1000

# Generate students NOT eligible for scholarship

attendance_low = np.random.randint(40, 75, 500)

exam_score_low = np.random.randint(35, 65, 500)

label_low = np.zeros(500)

# Generate students eligible for scholarship

attendance_high = np.random.randint(80, 100, 500)

exam_score_high = np.random.randint(75, 100, 500)

label_high = np.ones(500)

# Combine both classes

attendance = np.concatenate([
    attendance_low,
    attendance_high
])

exam_score = np.concatenate([
    exam_score_low,
    exam_score_high
])

scholarship = np.concatenate([
    label_low,
    label_high
])

# =========================================================
# Step 3 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Attendance': attendance,
    'Exam_Score': exam_score,
    'Scholarship_Eligible': scholarship
})

# Convert float labels to integer

dataset['Scholarship_Eligible'] = dataset[
    'Scholarship_Eligible'
].astype(int)

# =========================================================
# Step 4 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "scholarship_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as scholarship_dataset.csv")

# =========================================================
# Step 5 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "scholarship_dataset.csv"
)

# Display first 5 rows

print("\nFirst 5 Rows of Dataset:\n")

print(data.head())

# =========================================================
# Step 6 : Check Missing Values
# =========================================================

print("\nMissing Values:\n")

print(data.isnull().sum())

# =========================================================
# Step 7 : Separate Features and Target Variable
# =========================================================

# X -> input features
# y -> target variable

X = data[['Attendance', 'Exam_Score']]

y = data['Scholarship_Eligible']

# =========================================================
# Step 8 : Feature Scaling
# =========================================================

# SVM is distance-based algorithm
# so scaling is important

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# Step 9 : Split Dataset
# =========================================================

# 80% training
# 20% testing

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 10 : Train SVM Model
# =========================================================

# kernel='linear'
# because classes are linearly separable

model = SVC(
    kernel='linear'
)

# Train model

model.fit(X_train, y_train)

# =========================================================
# Step 11 : Predict Scholarship Eligibility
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
# SVM Decision Boundary
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows how SVM separates two classes.

# Purple points -> Not Eligible
# Yellow points -> Eligible

# Boundary line separates classes.

# Create mesh grid

x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1

y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01)
)

# Predict every point in mesh grid

Z = model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# Plot decision boundary

plt.figure(figsize=(8,6))

plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.3
)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=y
)

plt.xlabel("Scaled Attendance")

plt.ylabel("Scaled Exam Score")

plt.title("SVM Decision Boundary")

plt.grid()

plt.show()

# =========================================================
# Step 14 : Graph 2
# Confusion Matrix
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows correct and incorrect predictions.

# Top-left -> Correct Not Eligible
# Bottom-right -> Correct Eligible

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Not Eligible',
        'Eligible'
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================