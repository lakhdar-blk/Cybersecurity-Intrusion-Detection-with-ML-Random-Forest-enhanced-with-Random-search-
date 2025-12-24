#creating a model that can detect threats in a network
from sklearn.ensemble import RandomForestClassifier # pyright: ignore[reportMissingModuleSource]
import pandas as pd # pyright: ignore[reportMissingModuleSource]
import numpy as np # pyright: ignore[reportMissingModuleSource]
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # pyright: ignore[reportMissingModuleSource]
import matplotlib.pyplot as plt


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

"""core = data.corr(numeric_only=True)["attack_detected"].sort_values(ascending=False)
print(core)
input()"""


print(data.head())


#4- split the data into features and target variable
X = data.drop(columns=['attack_detected'])
y = data['attack_detected']

#5- split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#6- create and train the Random Forest model
model = RandomForestClassifier(random_state=60)
model.fit(X_train, y_train)

#7- make predictions
y_pred = model.predict(X_test)

#8- evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

print("confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))





"""numeric_features = [
    "network_packet_size",
    "protocol_type",
    "logins_attempts",
    "session_duration",
    "ecryption_used",
    "ip_reputation_score",
    "falied_logins",
    "browser_type",
    "unsual_time_access",
]

for col in numeric_features:
    data.boxplot(column=col, by="attack_detected")
    plt.title(f"{col} vs attack_detected")
    plt.xlabel("attack_detected")
    plt.ylabel(col)
    plt.suptitle("")
    plt.show()"""