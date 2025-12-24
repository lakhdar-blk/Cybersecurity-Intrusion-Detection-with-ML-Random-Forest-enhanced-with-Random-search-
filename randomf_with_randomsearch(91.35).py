#creating a model that can detect threats in a network
from sklearn.ensemble import RandomForestClassifier # pyright: ignore[reportMissingModuleSource]
import pandas as pd # pyright: ignore[reportMissingModuleSource]
import numpy as np # pyright: ignore[reportMissingModuleSource]
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import GridSearchCV, train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # pyright: ignore[reportMissingModuleSource]
import matplotlib.pyplot as plt

from sklearn.model_selection import RandomizedSearchCV # pyright: ignore[reportMissingModuleSource]


#1- load the data
data = pd.read_csv('cybersecurity_intrusion_data.csv')

#2- clean the data 
#let's dro the session id column (no need for it)
data.drop('session_id', axis=1, inplace=True)

#print(data.info())
print(data.shape) #the shape of the data
print(data.columns) #the list of column names

#remove duplicates
data.drop_duplicates(inplace=True)

#remove missing values
data.dropna(inplace=True)

#print(data.isnull().sum())


#3- label encoding for categorical features
encoder = LabelEncoder()
categorical_columns = ['protocol_type', 'encryption_used', 'browser_type']

for col in categorical_columns:
    data[col] = encoder.fit_transform(data[col])


"""corr = data.corr(numeric_only=True)["attack_detected"].sort_values(ascending=False)
print(corr)"""

print(data.head())

#4- split the data into features and target variable
X = data.drop(columns=['attack_detected'])
y = data['attack_detected']

#5- split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=70)

#6- create and train the Random Forest model
rf = RandomForestClassifier(random_state=70)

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
    n_iter=50,                 # number of random combos to try
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=42,
    verbose=2
)

random_s.fit(X_train, y_train)

print("Best params:", random_s.best_params_)
print("Best score:", random_s.best_score_)

#7- make predictions
y_pred = random_s.predict(X_test)

#8- evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

print("confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))








