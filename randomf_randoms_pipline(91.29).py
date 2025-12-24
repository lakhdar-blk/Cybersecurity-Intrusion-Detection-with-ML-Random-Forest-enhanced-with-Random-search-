import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


#------------------------------------------------------
# 1- Load data
#------------------------------------------------------
data = pd.read_csv("cybersecurity_intrusion_data.csv")

# Drop unnecessary column
data.drop("session_id", axis=1, inplace=True)

# Drop duplicates + missing values
data.drop_duplicates(inplace=True)
data.dropna(inplace=True)


#------------------------------------------------------
# 2- Split X & y
#------------------------------------------------------
X = data.drop(columns=["attack_detected"])
y = data["attack_detected"]


#------------------------------------------------------
# 3- Define categorical columns for encoding
#------------------------------------------------------
categorical_columns = ['protocol_type', 'encryption_used', 'browser_type']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop="first"), categorical_columns)
    ],
    remainder='passthrough'     # leave numerical features unchanged
)


#------------------------------------------------------
# 4- Build pipeline
#------------------------------------------------------
pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("rf", RandomForestClassifier(random_state=70))
])


#------------------------------------------------------
# 5- Hyperparameter search space for random forest
#------------------------------------------------------
param_grid = {
    "rf__n_estimators": [100, 300, 500],
    "rf__max_depth": [None, 10, 20, 50],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 4],
    "rf__max_features": ["auto", "sqrt", "log2"]
}


#------------------------------------------------------
# 6- RandomizedSearchCV
#------------------------------------------------------
random_s = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=42,
    verbose=2
)


# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=70
)

# fit search
random_s.fit(X_train, y_train)


print("Best parameters:", random_s.best_params_)
print("Best CV score:", random_s.best_score_)


#------------------------------------------------------
# 7- Predict + evaluate
#------------------------------------------------------
y_pred = random_s.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#8- CROSS-VALIDATION ON ENTIRE DATASET WITH BEST MODEL
best_rf = random_s.best_estimator_  # Get best model from RandomizedSearchCV

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(best_rf, X, y, cv=cv, scoring='accuracy')

print("Cross-validation accuracy scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())