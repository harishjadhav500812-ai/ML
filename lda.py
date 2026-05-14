# =========================================================
# EXPERIMENT 11
# LDA FOR STUDENT PERFORMANCE CLASSIFICATION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Linear Discriminant Analysis (LDA) model
# to reduce dimensions of student academic data while
# maximizing class separation between High Performers
# and Low Performers using a synthetically generated
# real-world dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# =========================================================
# Step 2 : Generate Realistic Student Dataset
# =========================================================

np.random.seed(42)

# Number of students
n = 500

# ---------------------------------------------------------
# Low Performers
# ---------------------------------------------------------

study_low = np.random.normal(15, 3, n)

attendance_low = np.random.normal(55, 5, n)

assignment_low = np.random.normal(50, 5, n)

internal_low = np.random.normal(48, 5, n)

# ---------------------------------------------------------
# High Performers
# ---------------------------------------------------------

study_high = np.random.normal(35, 4, n)

attendance_high = np.random.normal(85, 5, n)

assignment_high = np.random.normal(82, 5, n)

internal_high = np.random.normal(80, 5, n)

# =========================================================
# Step 3 : Combine Dataset
# =========================================================

study_hours = np.concatenate([
    study_low,
    study_high
])

attendance = np.concatenate([
    attendance_low,
    attendance_high
])

assignment_score = np.concatenate([
    assignment_low,
    assignment_high
])

internal_marks = np.concatenate([
    internal_low,
    internal_high
])

# Labels
performance = np.concatenate([
    np.zeros(n),
    np.ones(n)
])

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Study_Hours': study_hours,
    'Attendance': attendance,
    'Assignment_Score': assignment_score,
    'Internal_Marks': internal_marks,
    'Performance': performance
})

dataset['Performance'] = dataset[
    'Performance'
].astype(int)

# Keep values realistic

dataset = dataset.clip(
    lower=0,
    upper=100
)

dataset = dataset.round(2)

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "lda_student_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as lda_student_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "lda_student_dataset.csv"
)

print("\nFirst 5 Rows of Dataset:\n")

print(data.head())

# =========================================================
# Step 7 : Check Missing Values
# =========================================================

print("\nMissing Values:\n")

print(data.isnull().sum())

# =========================================================
# Step 8 : Separate Features and Target
# =========================================================

X = data.drop("Performance", axis=1)

y = data["Performance"]

# =========================================================
# Step 9 : Feature Scaling
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# Step 10 : Apply LDA
# =========================================================

lda = LinearDiscriminantAnalysis(
    n_components=1
)

X_lda = lda.fit_transform(X_scaled, y)

# =========================================================
# Step 11 : Graph 1
# Before LDA
# =========================================================

# Meaning:
# Shows original feature space.

plt.figure(figsize=(8,6))

plt.scatter(
    data['Attendance'],
    data['Internal_Marks'],
    c=y
)

plt.xlabel("Attendance")

plt.ylabel("Internal Marks")

plt.title("Before LDA - Original Data")

plt.grid()

plt.show()

# =========================================================
# Step 12 : Graph 2
# After LDA
# =========================================================

# Meaning:
# Shows class separation after LDA.

plt.figure(figsize=(8,6))

plt.scatter(
    X_lda,
    np.zeros_like(X_lda),
    c=y
)

plt.xlabel("Linear Discriminant 1")

plt.title("After LDA - Class Separation")

plt.grid()

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================