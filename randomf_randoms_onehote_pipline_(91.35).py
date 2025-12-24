# ============================================
# Threat detection with Pipeline + RandomSearch
# ============================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# 1 - load data
data = pd.read_csv("cybersecurity_intrusion_data.csv")

# 2 - remove unneeded cols
data.drop("session_id", axis=1, inplace=True)

# 3 - drop duplicates + missing
data.drop_duplicates(inplace=True)
data.dropna(inplace=True)

# categorical cols to encode
categorical_columns = ['protocol_type', 'encryption_used', 'browser_type']

# split X and y
X = data.drop(columns=['attack_detected'])
y = data['attack_detected']


"""import matplotlib.pyplot as plt

# Count classes
class_counts = y.value_counts()  # y is your target column 'attack_detected'

plt.figure(figsize=(6,6))
class_counts.plot(kind='pie', autopct='%1.1f%%', colors=['skyblue', 'salmon'])
plt.ylabel('')
plt.title("Class Distribution")
plt.show()"""


# 🔧 Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns)
    ],
    remainder='passthrough'    # leave non-categorical columns unchanged
)

# 🎯 Pipeline: preprocessing + model
pipeline = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('model', RandomForestClassifier(random_state=70, class_weight='balanced'))
])

# 4 - train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=70
)

# hyperparameters for RandomizedSearch
param_grid = {
    'model__n_estimators': [100, 300, 500],
    'model__max_depth': [None, 10, 20, 50],
    'model__min_samples_split': [2, 5, 10],
    'model__min_samples_leaf': [1, 2, 4],
    'model__max_features': ['sqrt']
}

# Randomized search
random_s = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=50,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=70,
    verbose=2
)

# fit the full pipeline
random_s.fit(X_train, y_train)

print("Best params:", random_s.best_params_)
print("Best CV F1:", random_s.best_score_)

# evaluate
y_pred = random_s.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

new_data = {
    'network_packet_size': [548],
    'protocol_type': ['TCP'],
    'login_attempts': [2],
    'session_duration': [186.14763834150762],
    'encryption_used': [None],  # missing value represented as None
    'ip_reputation_score': [0.4068986326067099],
    'failed_logins': [2],
    'browser_type': ['Safari'],
    'unusual_time_access': [1]
}

new_df = pd.DataFrame(new_data)

# Predict using your pipeline (RandomizedSearchCV)
prediction = random_s.predict(new_df)
probability = random_s.predict_proba(new_df)[:, 1]

print("Predicted class:", prediction[0])
print("Probability of attack:", probability[0])

import matplotlib.pyplot as plt
import pandas as pd

"""# y_pred from your RandomizedSearchCV
pred_counts = pd.Series(y_pred).value_counts()

plt.figure(figsize=(6,4))
pred_counts.plot(kind='bar', color=['skyblue', 'salmon'])
plt.title("Predicted Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Predictions")
plt.xticks(rotation=0)
plt.show()"""



"""from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Get the trained Random Forest from the pipeline
rf_model = random_s.best_estimator_['model']

# Plot the first tree in the Random Forest
plt.figure(figsize=(20,10))
plot_tree(
    rf_model.estimators_[0],  # first tree
    feature_names=random_s.best_estimator_['preprocessing'].get_feature_names_out(),
    class_names=['No Attack', 'Attack'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.show()

results = pd.DataFrame(random_s.cv_results_)

# Plot mean test F1 score vs number of estimators
plt.figure(figsize=(10,5))
for max_depth in results['param_model__max_depth'].unique():
    subset = results[results['param_model__max_depth'] == max_depth]
    plt.plot(subset['param_model__n_estimators'], subset['mean_test_score'], marker='o', label=f'max_depth={max_depth}')

plt.xlabel('n_estimators')
plt.ylabel('Mean CV F1 Score')
plt.title('Random Forest Hyperparameters vs F1 Score')
plt.legend()
plt.grid(True)
plt.show()"""


from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Attack','Attack'], yticklabels=['No Attack','Attack'])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()