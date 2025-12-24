#creating a model that can detect threats in a network
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#1- load the data
data = pd.read_csv('cybersecurity_intrusion_data.csv')

#2- clean the data 
data.drop('session_id', axis=1, inplace=True)
data.drop_duplicates(inplace=True)
data.dropna(inplace=True)

#3- one hot encoding for categorical features
categorical_columns = ['protocol_type', 'encryption_used', 'browser_type']
data = pd.get_dummies(data, columns=categorical_columns, drop_first=True)

#4- split the data into features and target variable
X = data.drop(columns=['attack_detected'])
y = data['attack_detected']

#5- split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=70)

#6- create Random Forest model
rf = RandomForestClassifier(random_state=70, class_weight='balanced')

# RandomizedSearchCV for hyperparameter tuning
param_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [None, 10, 20, 50],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['auto', 'sqrt', 'log2']
}

random_s = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=42,
    verbose=2
)

# Fit the model
random_s.fit(X_train, y_train)

print("Best params:", random_s.best_params_)
print("Best F1 score (train CV):", random_s.best_score_)

#7- Evaluate on test set
y_pred = random_s.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy*100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

#8- CROSS-VALIDATION ON ENTIRE DATASET WITH BEST MODEL
best_rf = random_s.best_estimator_  # Get best model from RandomizedSearchCV

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(best_rf, X, y, cv=cv, scoring='accuracy')

print("Cross-validation accuracy scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())
