# =========================================================
# EXPERIMENT 10
# PCA FOR STUDENT PERFORMANCE ANALYSIS
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Principal Component Analysis (PCA) model
# to reduce dimensions of student academic performance
# data while preserving maximum variance using a
# synthetically generated real-world dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================================================
# Step 2 : Generate Strongly Correlated Dataset
# =========================================================

np.random.seed(42)

# Number of students
n = 1000

# Hidden academic performance factor

performance = np.random.normal(
    loc=70,
    scale=10,
    size=n
)

# Generate correlated features

study_hours = (
    performance * 0.4
    + np.random.normal(0, 2, n)
)

attendance = (
    performance * 1.1
    + np.random.normal(0, 3, n)
)

assignment_score = (
    performance * 0.9
    + np.random.normal(0, 3, n)
)

internal_marks = (
    performance * 1.0
    + np.random.normal(0, 3, n)
)

project_score = (
    performance * 0.95
    + np.random.normal(0, 3, n)
)

communication_skill = (
    performance * 0.85
    + np.random.normal(0, 4, n)
)

# =========================================================
# Step 3 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Study_Hours': study_hours,
    'Attendance': attendance,
    'Assignment_Score': assignment_score,
    'Internal_Marks': internal_marks,
    'Project_Score': project_score,
    'Communication_Skill': communication_skill
})

# Keep values realistic

dataset = dataset.clip(
    lower=0,
    upper=100
)

dataset = dataset.round(2)

# =========================================================
# Step 4 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "student_performance_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as student_performance_dataset.csv")

# =========================================================
# Step 5 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "student_performance_dataset.csv"
)

print("\nFirst 5 Rows of Dataset:\n")

print(data.head())

# =========================================================
# Step 6 : Check Missing Values
# =========================================================

print("\nMissing Values:\n")

print(data.isnull().sum())

# =========================================================
# Step 7 : Feature Scaling
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

# =========================================================
# Step 8 : Apply PCA
# =========================================================

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(X_scaled)

# =========================================================
# Step 9 : Create PCA DataFrame
# =========================================================

pca_df = pd.DataFrame({
    'PC1': X_pca[:, 0],
    'PC2': X_pca[:, 1]
})

# =========================================================
# Step 10 : Explained Variance
# =========================================================

print("\nExplained Variance Ratio:\n")

print(pca.explained_variance_ratio_)

# =========================================================
# Step 11 : Graph 1
# Before PCA
# =========================================================

# Meaning:
# Shows correlated original features.

plt.figure(figsize=(8,6))

plt.scatter(
    data['Attendance'],
    data['Internal_Marks']
)

plt.xlabel("Attendance")

plt.ylabel("Internal Marks")

plt.title("Before PCA - Correlated Original Data")

plt.grid()

plt.show()

# =========================================================
# Step 12 : Graph 2
# After PCA
# =========================================================

# Meaning:
# Shows reduced-dimensional representation
# after PCA transformation.

plt.figure(figsize=(8,6))

plt.scatter(
    pca_df['PC1'],
    pca_df['PC2']
)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("After PCA - Reduced Dimensional Data")

plt.grid()

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================