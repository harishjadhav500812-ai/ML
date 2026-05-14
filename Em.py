# =========================================================
# EXPERIMENT 9
# EXPECTATION MAXIMIZATION (EM) ALGORITHM FOR
# CUSTOMER SEGMENTATION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop an Expectation Maximization (EM) model using
# Gaussian Mixture Model (GMM) to group customers into
# different segments based on annual income and
# spending score using a synthetically generated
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

# GaussianMixture -> EM algorithm implementation
from sklearn.mixture import GaussianMixture

# =========================================================
# Step 2 : Generate Realistic Customer Dataset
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
# Step 3 : Combine Dataset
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
    "em_customer_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as em_customer_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "em_customer_dataset.csv"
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

# EM is unsupervised learning
# so no target variable exists

X = data[['Annual_Income', 'Spending_Score']]

# =========================================================
# Step 9 : Train Gaussian Mixture Model
# =========================================================

# n_components -> number of clusters

model = GaussianMixture(
    n_components=4,
    random_state=42
)

# Train model

model.fit(X)

# Predict cluster labels

clusters = model.predict(X)

# =========================================================
# Step 10 : Add Cluster Labels
# =========================================================

data['Cluster'] = clusters

# =========================================================
# Step 11 : Graph 1
# Customer Segmentation using EM
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows customer groups identified by
# Expectation Maximization algorithm.

# Different colors represent different clusters.

plt.figure(figsize=(8,6))

plt.scatter(
    X['Annual_Income'],
    X['Spending_Score'],
    c=clusters,
    cmap='viridis',
    s=40
)

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.title("Customer Segmentation using EM Algorithm")

plt.grid()

plt.show()

# =========================================================
# Step 12 : Graph 2
# Cluster Distribution
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows number of customers present
# in each cluster formed by EM algorithm.

# Each bar represents one customer segment.

cluster_counts = data['Cluster'].value_counts()

plt.figure(figsize=(7,5))

plt.bar(
    cluster_counts.index,
    cluster_counts.values
)

plt.xlabel("Cluster")

plt.ylabel("Number of Customers")

plt.title("Customer Distribution Across Clusters")

plt.grid()

plt.show()


# =========================================================
# Graph 2
# Cluster Mean Visualization
# =========================================================

# Meaning:
# Shows average income and spending score
# for each cluster.

cluster_means = data.groupby('Cluster').mean()

cluster_means.plot(
    kind='bar',
    figsize=(8,5)
)

plt.title("Average Feature Values for Each Cluster")

plt.ylabel("Average Value")

plt.grid()

plt.show()
# =========================================================
# END OF EXPERIMENT
# =========================================================