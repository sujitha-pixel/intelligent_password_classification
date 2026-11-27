
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("screenshots", exist_ok=True)

print("MODEL EVALUATION STARTED")

# Load test dataset
test_data = pd.read_csv("dataset/test_data.csv")

features = [
    "length",
    "special_char_count",
    "num_char_count",
    "upper_char_count",
    "lower_char_count"
]

X_test = test_data[features]

encoder = joblib.load("models/label_encoder.pkl")
y_test = encoder.transform(test_data["strength"])

# Load trained models
rf_model = joblib.load("models/random_forest.pkl")
lr_model = joblib.load("models/logistic_regression.pkl")
scaler = joblib.load("models/scaler.pkl")

X_test_scaled = scaler.transform(X_test)

models = {
    "Random Forest": (rf_model, X_test),
    "Logistic Regression": (lr_model, X_test_scaled)
}

results = []

# Evaluate both models
for name, (model, X) in models.items():

    print("\n", name, "EVALUATION")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    roc_auc = roc_auc_score(
        y_test, probabilities, multi_class="ovr", average="weighted"
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_test,
        predictions,
        target_names=encoder.classes_,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    )

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(
        "screenshots/" + name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )
    plt.close()

# Model comparison
comparison = pd.DataFrame(results)
print("\nMODEL COMPARISON:")
print(comparison.to_string(index=False))

comparison.to_csv(
    "model_evaluation_results.csv",
    index=False
)

# Comparison chart
comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("screenshots/model_comparison.png")
plt.close()

# 3-Fold Stratified Cross Validation
print("\n3-FOLD STRATIFIED CROSS VALIDATION")

# Use a stratified 100,000-record sample to reduce computation time
train_data = pd.read_csv("dataset/train_data.csv")

cv_sample = train_data.sample(
    n=min(100000, len(train_data)),
    random_state=42
)

X_cv = cv_sample[features]
y_cv = encoder.transform(cv_sample["strength"])

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

rf_cv_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

lr_cv_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=300,
        C=1.0,
        solver="lbfgs"
    )
)

for name, model in [
    ("Random Forest", rf_cv_model),
    ("Logistic Regression", lr_cv_model)
]:
    scores = cross_val_score(
        model,
        X_cv,
        y_cv,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    print("\n", name)
    print("Fold Scores:", scores)
    print("Mean Accuracy:", round(scores.mean(), 4))
    print("Standard Deviation:", round(scores.std(), 4))

print("\nALL EVALUATION FILES SAVED")
print("\nTASK 7 COMPLETED SUCCESSFULLY!")
