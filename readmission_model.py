# -----------------------------------------------------------------
# Assignment: AI for Software Engineering
# Part 2: Case Study Application (Patient Readmission)
# This script builds a model to predict 30-day readmission risk.
# -----------------------------------------------------------------

# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
import numpy as np

# --- 1. Create Hypothetical Dataset ---
# In a real project, this data would be loaded from a CSV or database (e.g., pd.read_csv(...))
# We create a small, hypothetical dataset based on our Data Strategy.
data = {
    'age': [75, 50, 68, 82, 45, 60, 71, 78, 55, 63],
    'length_of_stay': [5, 3, 7, 10, 2, 4, 6, 8, 5, 4],
    'num_admissions_last_6_months': [2, 0, 1, 3, 0, 1, 0, 2, 0, 1],
    'primary_diagnosis': ['CHF', 'Diabetes', 'Pneumonia', 'CHF', 'Diabetes', 'COPD', 'Pneumonia', 'CHF', 'COPD', 'Diabetes'],
    'lab_result_A1c': [7.8, 6.1, 5.9, 8.2, 6.5, 7.1, 6.2, 8.0, 7.3, 6.8],
    'readmitted': [1, 0, 0, 1, 0, 0, 0, 1, 1, 0]  # Target variable: 1 = Readmitted, 0 = Not Readmitted
}

df = pd.DataFrame(data)

print("--- 1. Raw Hypothetical Data ---")
print(df.head())
print("\n")

# --- 2. Data Strategy & Preprocessing ---

# Define features (X) and target (y)
X = df.drop('readmitted', axis=1)
y = df['readmitted']

# Identify numerical and categorical features
# We treat 'lab_result_A1c' as numerical
numerical_features = ['age', 'length_of_stay', 'num_admissions_last_6_months', 'lab_result_A1c']
categorical_features = ['primary_diagnosis']

# Create a preprocessing pipeline
# This pipeline does two things:
# 1. 'StandardScaler' scales all numerical features.
# 2. 'OneHotEncoder' converts categorical features into numerical ones.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features)
    ])

# --- 3. Model Development (Data Split) ---

# Split data into training and testing sets (80% train, 20% test for this small dataset)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply the preprocessing pipeline to our data
# We 'fit_transform' on the training data and ONLY 'transform' on the test data
# This prevents "data leakage" from the test set.
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# --- 4. Model Training (Logistic Regression) ---

# Initialize the Logistic Regression model
# We use 'C=1.0' which is the default and applies L2 Regularization (as discussed in Part 2).
# 'solver="liblinear"' is good for small datasets.
model = LogisticRegression(C=1.0, solver='liblinear', random_state=42)

# Train the model on the processed training data
model.fit(X_train_processed, y_train)

print("--- 2. Model Training ---")
print("Model trained successfully: Logistic Regression")
print("\n")

# --- 5. Evaluation ---

# Make predictions on the unseen test data
y_pred = model.predict(X_test_processed)

# Calculate and print the evaluation metrics from the assignment
# NOTE: With a test set of only 2 samples, these metrics will be extreme (0% or 100%).
# In a real project with thousands of samples, these numbers would be more balanced.

# Calculate Confusion Matrix
# (For the test set [1, 1] and prediction [1, 0])
# TN = 0, FP = 0
# FN = 1 (Actual 1, Predicted 0), TP = 1 (Actual 1, Predicted 1)
cm = confusion_matrix(y_test, y_pred)

print("--- 3. Model Evaluation (on Test Set) ---")
print("Confusion Matrix:")
print(cm)
print("\n")

# 
# Visual of the matrix:
#        Predicted: 0  |  Predicted: 1
# Actual: 0 |     TN     |     FP
# Actual: 1 |     FN     |     TP

# Calculate Precision
# Precision = TP / (TP + FP)
# Using 'zero_division=0' to avoid errors if the denominator is 0 (which can happen on a tiny test set)
precision = precision_score(y_test, y_pred, zero_division=0)
print(f"Precision: {precision:.2f}")

# Calculate Recall
# Recall = TP / (TP + FN)
recall = recall_score(y_test, y_pred, zero_division=0)
print(f"Recall: {recall:.2f}")

print("\n")


# --- 6. Interpretability (Bonus) ---
# This shows *why* the model makes its decisions (as discussed in Part 2)

print("--- 4. Model Interpretability ---")
print("Model Coefficients (Feature Importance):")

# Get feature names from the preprocessor
cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
all_feature_names = numerical_features + list(cat_feature_names)

# Match coefficients to feature names
coefficients = pd.DataFrame(model.coef_[0], index=all_feature_names, columns=['Coefficient'])
coefficients_sorted = coefficients.abs().sort_values(by='Coefficient', ascending=False)

print("Features sorted by importance:")
print(coefficients_sorted)

print("\n*Positive coefficient = increases readmission risk")
print("*Negative coefficient = decreases readmission risk")