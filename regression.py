# =========================================================
# EXPERIMENT 1
# LINEAR REGRESSION FOR HOUSE PRICE PREDICTION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Linear Regression model to predict house prices
# based on features such as income, house age, number of rooms,
# population, and occupancy using a synthetically generated
# real-world housing dataset.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =========================================================
# Step 2 : Generate Realistic Housing Dataset
# =========================================================

# random seed ensures same dataset every run
np.random.seed(42)

# Number of records
n = 1000

# ---------------------------------------------------------
# Generate realistic feature values
# ---------------------------------------------------------

# Median annual income
median_income = np.random.randint(
    30000,
    150000,
    n
)

# House age in years
house_age = np.random.randint(
    1,
    50,
    n
)

# Number of rooms
average_rooms = np.random.randint(
    2,
    10,
    n
)

# Population in locality
population = np.random.randint(
    500,
    50000,
    n
)

# Occupancy count
occupancy = np.random.randint(
    1,
    6,
    n
)

# =========================================================
# Step 3 : Generate Realistic House Prices
# =========================================================

# House prices depend on:
# income, rooms, house age,
# population and occupancy

house_price = (
    median_income * 5
    + average_rooms * 10000
    - house_age * 2000
    + population * 2
    + occupancy * 5000
    + np.random.randint(-50000, 50000, n)
)

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Median_Income': median_income,
    'House_Age': house_age,
    'Average_Rooms': average_rooms,
    'Population': population,
    'Occupancy': occupancy,
    'House_Price': house_price
})

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "housing_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as housing_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "housing_dataset.csv"
)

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

X = data.drop(
    "House_Price",
    axis=1
)

y = data["House_Price"]

# =========================================================
# Step 9 : Feature Scaling
# =========================================================

# Scaling brings all features
# into same numerical range

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# Step 10 : Split Dataset
# =========================================================

# 80% training data
# 20% testing data

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 11 : Train Linear Regression Model
# =========================================================

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

# =========================================================
# Step 12 : Predict House Prices
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# Step 13 : Model Evaluation
# =========================================================

print("\nModel Evaluation:\n")

# R2 Score:
# closer to 1 means better model

print("R2 Score =",
      r2_score(y_test, y_pred))

# Mean Squared Error:
# lower value means lower prediction error

print("Mean Squared Error =",
      mean_squared_error(y_test, y_pred))

# =========================================================
# Step 14 : Predict New House Price
# =========================================================

# Example input:
# [Income, Age, Rooms, Population, Occupancy]

new_house = [[85000, 10, 6, 20000, 4]]

# Scale input data

new_house_scaled = scaler.transform(
    new_house
)

# Predict house price

predicted_price = model.predict(
    new_house_scaled
)

# Display prediction

print("\nPredicted House Price =",
      predicted_price[0])

# =========================================================
# Step 15 : Graph 1
# Regression Line
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows relationship between
# Median Income and House Price.

# Blue dots -> actual data points
# Red line -> regression line

# Using single feature because
# regression line is visualized in 2D

X_single = data[['Median_Income']]

y_single = data['House_Price']

# Train model using one feature

single_model = LinearRegression()

single_model.fit(
    X_single,
    y_single
)

# Predict values

y_single_pred = single_model.predict(
    X_single
)

# Sort values for proper regression line

sorted_index = X_single.values.flatten().argsort()

X_sorted = X_single.values.flatten()[sorted_index]

y_sorted = y_single_pred[sorted_index]

# Plot graph

plt.figure(figsize=(8, 6))

plt.scatter(
    X_single,
    y_single,
    color='blue',
    alpha=0.5,
    label='Actual Data'
)

plt.plot(
    X_sorted,
    y_sorted,
    color='red',
    linewidth=3,
    label='Regression Line'
)

plt.xlabel("Median Income")

plt.ylabel("House Price")

plt.title("Regression Line")

plt.legend()

plt.grid()

plt.show()

# =========================================================
# Step 16 : Graph 2
# Actual vs Predicted Prices
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows comparison between
# actual and predicted house prices.

# Points near diagonal line
# indicate accurate predictions.

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.grid()

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================
