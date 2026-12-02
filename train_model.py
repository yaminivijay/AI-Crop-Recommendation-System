# AI-Based Crop Recommendation System
# Machine Learning Model Training

import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Step 1: Load Dataset
data = pd.read_csv("dataset/Crop_recommendation.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# Step 2: Separate Input and Output
X = data.drop("label", axis=1)
y = data["label"]

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Create Random Forest Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Step 5: Train Model
model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 6: Test Model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Save Model
os.makedirs("model", exist_ok=True)

with open("model/crop_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")
print("Saved Location: model/crop_model.pkl")