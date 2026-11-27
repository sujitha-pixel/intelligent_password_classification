
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Create model folder
os.makedirs("models", exist_ok=True)

print("MODEL TRAINING STARTED")

# Load training and testing data
train_data = pd.read_csv("dataset/train_data.csv")
test_data = pd.read_csv("dataset/test_data.csv")

# Select features
features = [
    "length",
    "special_char_count",
    "num_char_count",
    "upper_char_count",
    "lower_char_count"
]

X_train = train_data[features]
X_test = test_data[features]

# Encode target labels
encoder = LabelEncoder()

y_train = encoder.fit_transform(train_data["strength"])
y_test = encoder.transform(test_data["strength"])

# Apply StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nSCALING COMPLETED")

# Random Forest Model
print("\nTRAINING RANDOM FOREST...")

rf_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("RANDOM FOREST TRAINING COMPLETED")

# Logistic Regression Model
print("\nTRAINING LOGISTIC REGRESSION...")

lr_model = LogisticRegression(
    max_iter=300,
    C=1.0,
    solver="lbfgs"
)

lr_model.fit(X_train_scaled, y_train)

print("LOGISTIC REGRESSION TRAINING COMPLETED")

# Save trained models
joblib.dump(rf_model, "models/random_forest.pkl")
joblib.dump(lr_model, "models/logistic_regression.pkl")

# Save scaler and encoder
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

# Display model details
print("\nTRAINING DATA SIZE:", X_train.shape)
print("TESTING DATA SIZE:", X_test.shape)

print("\nMODEL CLASSES:")
print(encoder.classes_)

print("\nSAVED MODEL FILES:")
print(os.listdir("models"))

print("\nTASK 6 COMPLETED SUCCESSFULLY!")
