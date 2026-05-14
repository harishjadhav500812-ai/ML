# =========================================================
# EXPERIMENT 8
# ADABOOST FOR EMAIL SPAM DETECTION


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

# AdaBoostClassifier -> AdaBoost algorithm
from sklearn.ensemble import AdaBoostClassifier

# DecisionTreeClassifier -> weak learner
from sklearn.tree import DecisionTreeClassifier

# Evaluation metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# =========================================================
# Step 2 : Generate Realistic Email Dataset
# =========================================================

# random seed ensures same dataset every run
np.random.seed(42)

# Number of records
n = 1000

# ---------------------------------------------------------
# Generate Non-Spam Emails
# ---------------------------------------------------------

# Non-spam emails may still contain
# some links and special characters

normal_links = np.random.randint(0, 7, 500)

normal_special_chars = np.random.randint(0, 25, 500)

normal_email_length = np.random.randint(150, 700, 500)

normal_uppercase_words = np.random.randint(0, 10, 500)

normal_label = np.zeros(500)

# ---------------------------------------------------------
# Generate Spam Emails
# ---------------------------------------------------------

# Spam emails generally contain:
# more links
# more special characters
# shorter text
# more uppercase words

# Slight overlap added intentionally
# to create realistic classification

spam_links = np.random.randint(4, 15, 500)

spam_special_chars = np.random.randint(15, 70, 500)

spam_email_length = np.random.randint(50, 400, 500)

spam_uppercase_words = np.random.randint(5, 35, 500)

spam_label = np.ones(500)

# =========================================================
# Step 3 : Combine Dataset
# =========================================================

number_of_links = np.concatenate([
    normal_links,
    spam_links
])

special_characters = np.concatenate([
    normal_special_chars,
    spam_special_chars
])

email_length = np.concatenate([
    normal_email_length,
    spam_email_length
])

uppercase_words = np.concatenate([
    normal_uppercase_words,
    spam_uppercase_words
])

spam = np.concatenate([
    normal_label,
    spam_label
])

# =========================================================
# Step 4 : Create DataFrame
# =========================================================

dataset = pd.DataFrame({
    'Number_of_Links': number_of_links,
    'Special_Characters': special_characters,
    'Email_Length': email_length,
    'Uppercase_Words': uppercase_words,
    'Spam': spam
})

# Convert labels into integers

dataset['Spam'] = dataset['Spam'].astype(int)

# =========================================================
# Step 5 : Save Dataset as CSV File
# =========================================================

dataset.to_csv(
    "spam_detection_dataset.csv",
    index=False
)

print("\nDataset generated successfully.")

print("CSV file saved as spam_detection_dataset.csv")

# =========================================================
# Step 6 : Read Dataset from CSV File
# =========================================================

data = pd.read_csv(
    "spam_detection_dataset.csv"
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

X = data.drop("Spam", axis=1)

y = data["Spam"]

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
# Step 10 : Create Weak Learner
# =========================================================

# AdaBoost combines many weak learners

# Decision stump:
# tree with depth 1

weak_learner = DecisionTreeClassifier(
    max_depth=1
)

# =========================================================
# Step 11 : Train AdaBoost Model
# =========================================================

model = AdaBoostClassifier(
    estimator=weak_learner,
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

# Train model

model.fit(X_train, y_train)

# =========================================================
# Step 12 : Predict Spam Emails
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# Step 13 : Evaluate Model
# =========================================================

print("\nModel Evaluation:\n")

# Accuracy:
# percentage of correct predictions

print("Accuracy =",
      accuracy_score(y_test, y_pred))

# =========================================================
# Step 14 : Graph 1
# Feature Importance
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows which features contribute most
# to spam classification.

# Higher bar means more important feature.

feature_importance = model.feature_importances_

feature_names = X.columns

plt.figure(figsize=(8,5))

plt.bar(
    feature_names,
    feature_importance
)

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.title("Feature Importance in AdaBoost")

plt.grid()

plt.show()

# =========================================================
# Step 15 : Graph 2
# Confusion Matrix
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Shows correct and incorrect predictions.

# Top-left -> Correct Not Spam
# Bottom-right -> Correct Spam

# Off-diagonal values indicate mistakes.

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Not Spam',
        'Spam'
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# END OF EXPERIMENT
# =========================================================