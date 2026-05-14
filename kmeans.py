# =========================================================
# EXPERIMENT 7
# K-MEANS CLUSTERING FOR CUSTOMER SEGMENTATION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a K-Means Clustering model to group customers
# into different segments based on annual income
# and spending score using a synthetically generated
# real-world dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

# numpy -> used for numerical operations
import numpy as np

# pandas -> used for dataset handling
import pandas as pd

# matplotlib -> used for plotting graphs
import matplotlib.pyplot as plt

# KMeans -> K-Means clustering algorithm
from sklearn.cluster import KMeans

# =========================================================
# Step 2 : Generate Realistic and Well-Separated Dataset
# =========================================================

# random seed ensures same output every run
np.random.seed(42)

# Number of customers per cluster
n = 200

# ---------------------------------------------------------
# Cluster 1 : Budget Customers
# Low Income - Low Spending
# ---------------------------------------------------------

income_1 = np.random.normal(
    loc=30000,
    scale=3000,
    size=n
)

spending_1 = np.random.normal(
    loc=25,
    scale=5,
    size=n
)

# ---------------------------------------------------------
# Cluster 2 : Standard Customers
# Medium Income - Medium Spending
# ---------------------------------------------------------

income_2 = np.random.normal(
    loc=60000,
    scale=4000,
    size=n
)

spending_2 = np.random.normal(
    loc=55,
    scale=6,
    size=n
)

# ---------------------------------------------------------
# Cluster 3 : Premium Customers
# High Income - High Spending
# ---------------------------------------------------------

income_3 = np.random.normal(
    loc=130000,
    scale=5000,
    size=n
)

spending_3 = np.random.normal(
    loc=85,
    scale=6,
    size=n
)

# ---------------------------------------------------------
# Cluster 4 : Careful Customers
# High Income - Low Spending
# ---------------------------------------------------------

income_4 = np.random.normal(
    loc=100000,
    scale=4000,
    size=n
)

spending_4 = np.random.normal(
    loc=25,
    scale=5,
    size=n
)

# =========================================================
# Step 3 : Combine All Clusters
# =========================================================

annual_income = np.concatenate([
    income_1,
    income_2,
    income_3,
    income_4
])

spending_score = np.concatenate([
    spending_1,
    spending_2,
    spending_3,
    spending_4
])

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Annual_Income': annual_income,
    'Spending_Score': spending_score
})

# Convert values into realistic integers

dataset['Annual_Income'] = (
    dataset['Annual_Income']
    .clip(lower=10000)
    .astype(int)
)

dataset['Spending_Score'] = (
    dataset['Spending_Score']
    .clip(lower=1, upper=100)
    .astype(int)
)

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "customer_segmentation_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as customer_segmentation_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "customer_segmentation_dataset.csv"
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
# Step 8 : Select Features
# =========================================================

# K-Means is unsupervised learning
# so target variable is not present

X = data[['Annual_Income', 'Spending_Score']]

# =========================================================
# Step 9 : Elbow Method
# =========================================================

# WCSS -> Within Cluster Sum of Squares

# Used to determine optimal number of clusters

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42
    )

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

# =========================================================
# Step 10 : Graph 1
# Elbow Method
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Helps identify optimal number of clusters.

# Elbow point indicates best cluster count.

plt.figure(figsize=(7,5))

plt.plot(
    range(1, 11),
    wcss,
    marker='o'
)

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.title("Elbow Method")

plt.grid()

plt.show()

# =========================================================
# Step 11 : Train K-Means Model
# =========================================================

# Based on elbow method:
# optimal clusters = 4

model = KMeans(
    n_clusters=4,
    random_state=42
)

# Predict cluster labels

clusters = model.fit_predict(X)

# =========================================================
# Step 12 : Add Cluster Labels
# =========================================================

data['Cluster'] = clusters

# =========================================================
# Step 13 : Graph 2
# Customer Segmentation Clusters
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows customer groups formed by K-Means.

# Different colors represent different clusters.

# Red X marks represent cluster centroids.

plt.figure(figsize=(9,6))

plt.scatter(
    X['Annual_Income'],
    X['Spending_Score'],
    c=clusters,
    cmap='viridis',
    s=40
)

# Plot centroids

plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    s=350,
    c='red',
    marker='X',
    label='Centroids'
)

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.title("Customer Segmentation using K-Means")

plt.legend()

plt.grid()

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================