# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 14:47:57 2025

@author: simra
"""

#Step 1

import pandas as pd

# Read the CSV file into a DataFrame
df = pd.read_csv("Project 1 Data.csv")
df = df.dropna()
df = df.reset_index(drop=True)
# Display info
print(df.info())
# Display first few rows of the dataframe
print(df.head())

#Step 2

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

print(df.describe())
print("Skewness:\n", df.skew()) #shows asymmetry of the data distribution
print("Kurtosis:\n", df.kurtosis()) # Kurtosis is used to see if the data is
# heavytailed or light tailed to visualize distribution of individual features.

# Histogram with KDE
sns.histplot(df['X'], kde=True)
plt.title("X")
plt.show()
sns.histplot(df['Y'], kde=True)
plt.title("Y")
plt.show()
sns.histplot(df['Z'], kde=True)
plt.title("Z")
plt.show()
sns.histplot(df['Step'], kde=True)
plt.title("Step")
plt.show()


# 3D scatter plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(df['X'], df['Y'], df['Z'], c=df['Step'], cmap='magma')

# Add labels and legend
ax.set_xlabel('X Coordinates')
ax.set_ylabel('Y Coordinates')
ax.set_zlabel('Z Coordinates')
plt.title('3D Scatter Plot of Coordinates by Step')
plt.colorbar(scatter, ax=ax, label='Step')
plt.show()


# Pair plot of X, Y, Z vs. Step
sns.pairplot(df, vars=['X', 'Y', 'Z'], hue='Step', palette='magma')
plt.suptitle("Pair Plot of Coordinates by Step", y=1.02)
plt.show()

#Step 3

import pandas as pd
import seaborn as sns

# Calculate the correlation matrix of a dataframe
corr_matrix = df.corr(method = 'pearson')

# Plot the correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='viridis', linewidths=0.5)
plt.title("Correlation Matrix of Features with the Target Variable-Step")
plt.show()

#Step 4

from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report

#splitting
df["step_category"] = df["Step"]

my_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in my_splitter.split(df, df["step_category"]):
    strat_df_train = df.loc[train_index].reset_index(drop=True)
    strat_df_test = df.loc[test_index].reset_index(drop=True)

strat_df_train = strat_df_train.drop(columns=["step_category"], axis=1)
strat_df_test = strat_df_test.drop(columns=["step_category"], axis=1)

X_train = strat_df_train.drop("Step", axis=1)
y_train = strat_df_train["Step"]
X_test = strat_df_test.drop("Step", axis=1)
y_test = strat_df_test["Step"]

scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)


corr_matrixx = X_train.corr()
# Plot the correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrixx, annot=True, cmap='viridis', linewidths=0.5)
plt.title("Correlation Matrix of scaled data")
plt.show()


# Logistic Regression
logistic_reg = LogisticRegression(max_iter=2000)
param_grid_lr = {
    'penalty': ['l2'],
    'C': [0.1, 1, 10, 100]
}
grid_search_lr = GridSearchCV(logistic_reg, param_grid_lr, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_lr.fit(X_train_scaled_df, y_train)
best_model_lr = grid_search_lr.best_estimator_
print("Best Logistic Regression Model:", best_model_lr)

# Support Vector Machine (SVM)
svm = SVC()
param_grid_svm = {
    'kernel': ['linear', 'rbf'],
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto']
}
grid_search_svm = GridSearchCV(svm, param_grid_svm, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_svm.fit(X_train_scaled_df, y_train)
best_model_svm = grid_search_svm.best_estimator_
print("Best SVM Model:", best_model_svm)

# Decision Tree
decision_tree = DecisionTreeClassifier(random_state=42)
param_grid_dt = {
    'max_depth': [None, 5, 10, 15],  # Adjusted depths considering typical tree structures
    'min_samples_split': [2, 10, 20],  # Increased options for splits
    'min_samples_leaf': [1, 5, 10]     # Increased to make the model less likely to overfit
}
grid_search_dt = GridSearchCV(decision_tree, param_grid_dt, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_dt.fit(X_train_scaled_df, y_train)
best_model_dt = grid_search_dt.best_estimator_
print("Best Decision Tree Model:", best_model_dt)

# Random Forest
random_forest = RandomForestClassifier(random_state=42)
param_grid_rf = {
    'n_estimators': [30, 50, 100],  # More estimators for better performance
    'max_depth': [None, 10, 20],  # Reduced to make training faster
    'min_samples_split': [2, 10, 20],  # Increased options for splits
    'min_samples_leaf': [1, 5, 10],    # More leaf nodes to avoid overfitting
    'max_features': ['sqrt', 'log2']   # Commonly used values for max_features in classification
}
random_search_rf = RandomizedSearchCV(
    random_forest,
    param_distributions=param_grid_rf,
    n_iter=50,             # Number of parameter settings sampled
    cv=5,                  # Number of cross-validation folds
    scoring='accuracy',    # Scoring metric for evaluation
    random_state=42,
    n_jobs=-1              # Use all available cores
)

random_search_rf.fit(X_train_scaled_df, y_train)
best_model_rf_random = random_search_rf.best_estimator_
print("Best Random Forest Model (RandomizedSearchCV):", best_model_rf_random)


# Logistic Regression
y_test_pred_lr = best_model_lr.predict(X_test_scaled_df)
accuracy_test_lr = accuracy_score(y_test, y_test_pred_lr)
print(f"Logistic Regression - Accuracy (Test): {accuracy_test_lr}")
print("Classification Report (Logistic Regression):")
print(classification_report(y_test, y_test_pred_lr))

# Support Vector Machine (SVM)
y_test_pred_svm = best_model_svm.predict(X_test_scaled_df)
accuracy_test_svm = accuracy_score(y_test, y_test_pred_svm)
print(f"SVM - Accuracy (Test): {accuracy_test_svm}")
print("Classification Report (SVM):")
print(classification_report(y_test, y_test_pred_svm))

# Decision Tree
y_test_pred_dt = best_model_dt.predict(X_test_scaled_df)
accuracy_test_dt = accuracy_score(y_test, y_test_pred_dt)
print(f"Decision Tree - Accuracy (Test): {accuracy_test_dt}")
print("Classification Report (Decision Tree):")
print(classification_report(y_test, y_test_pred_dt))

# Random Forest with RandomizedSearchCV
y_test_pred_rf_random = best_model_rf_random.predict(X_test_scaled_df)
accuracy_test_rf_random = accuracy_score(y_test, y_test_pred_rf_random)
print(f"Random Forest (RandomizedSearchCV) - Accuracy (Test): {accuracy_test_rf_random}")
print("Classification Report (Random Forest - RandomizedSearchCV):")
print(classification_report(y_test, y_test_pred_rf_random))

#Step 5


from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, f1_score,ConfusionMatrixDisplay

# Confusion Matrix for Logistic Regression
conf_matrix_lr = confusion_matrix(y_test, y_test_pred_lr)
# Display Confusion Matrix for Logistic Regression
disp=ConfusionMatrixDisplay(confusion_matrix=conf_matrix_lr)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for Logistic Regression')
plt.show()
print("Confusion Matrix (Logistic Regression):")
print(conf_matrix_lr)

# Confusion Matrix for SVM
conf_matrix_svm = confusion_matrix(y_test, y_test_pred_svm)
# Display Confusion Matrix for SVM
disp=ConfusionMatrixDisplay(confusion_matrix=conf_matrix_svm)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for SVM')
plt.show()
print("Confusion Matrix (SVM):")
print(conf_matrix_svm)

# Confusion Matrix for Decision Tree
conf_matrix_dt = confusion_matrix(y_test, y_test_pred_dt)
# Display Confusion Matrix for Decision Tree
disp=ConfusionMatrixDisplay(confusion_matrix=conf_matrix_dt)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for Decision Tree')
plt.show()
print("Confusion Matrix (Decision Tree):")
print(conf_matrix_dt)

# Confusion Matrix for Random Forest
conf_matrix_rf_random = confusion_matrix(y_test, y_test_pred_rf_random)
# Display Confusion Matrix for Random Forest
disp=ConfusionMatrixDisplay(confusion_matrix=conf_matrix_rf_random)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for Random Forest')
plt.show()
print("Confusion Matrix (Random Forest - RandomizedSearchCV):")
print(conf_matrix_rf_random)

#Step 6

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Define the base models
base_models = [
    ('lr', best_model_lr),  # Pre-trained Logistic Regression model
    ('rf', best_model_rf_random)  # Pre-trained Random Forest model
]


meta_model = LogisticRegression(max_iter=2000)


stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)


stacking_clf.fit(X_train_scaled_df, y_train)


y_test_pred_stacking = stacking_clf.predict(X_test_scaled_df)


accuracy_stacking = accuracy_score(y_test, y_test_pred_stacking)
classification_report_stacking = classification_report(y_test, y_test_pred_stacking)
conf_matrix_stacking = confusion_matrix(y_test, y_test_pred_stacking)

# Print the results
print(f"Stacking Classifier - Accuracy: {accuracy_stacking}")
print("Classification Report (Stacking Classifier):")
print(classification_report_stacking)
print("Confusion Matrix (Stacking Classifier):")
print(conf_matrix_stacking)

# Create and display the confusion matrix
conf_matrix_stack = confusion_matrix(y_test, y_test_pred_stacking)
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix_stack, annot=True, cmap='Blues', fmt='d')
plt.title('Confusion Matrix (Stacking Classifier)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

#Step 7

import joblib

best_stacking_model = stacking_clf

joblib.dump(best_stacking_model, 'stacking_classifier_model.joblib')
print("The model is saved successfully!")

loaded_model = joblib.load('stacking_classifier_model.joblib')
print("The model is loaded successfully!")

new_data = [[9.375, 3.0625, 1.51],[6.995, 5.125, 0.3875],[0, 3.0625, 1.93],[9.4, 3, 1.8],[9.4, 3, 1.3]]
new_data = pd.DataFrame(new_data, columns=['X', 'Y', 'Z'])
new_data_scaled = scaler.transform(new_data)

# Make predictions using the loaded model
predictions = loaded_model.predict(new_data_scaled)
print("Predicted Maintenance Steps:", predictions)

