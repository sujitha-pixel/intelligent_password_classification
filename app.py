
from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# Load trained models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
lr_model = joblib.load(os.path.join(MODEL_DIR, "logistic_regression.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Select the model for prediction
MODEL_NAME = "random_forest"


def extract_features(password):
    return [[
        len(password),
        sum(not ch.isalnum() for ch in password),
        sum(ch.isdigit() for ch in password),
        sum(ch.isupper() for ch in password),
        sum(ch.islower() for ch in password)
    ]]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    password = request.form.get("password", "")

    if not password:
        return render_template(
            "index.html",
            message="Please enter a sample password."
        )

    features = extract_features(password)

    if MODEL_NAME == "logistic_regression":
        features = scaler.transform(features)
        prediction_id = lr_model.predict(features)[0]
    else:
        prediction_id = rf_model.predict(features)[0]

    prediction = encoder.inverse_transform([prediction_id])[0]

    messages = {
        "Weak": "This sample password is classified as Weak.",
        "Medium": "This sample password is classified as Medium.",
        "Strong": "This sample password is classified as Strong."
    }

    return render_template(
        "index.html",
        prediction=prediction,
        message=messages.get(prediction, "Prediction completed.")
    )


if __name__ == "__main__":
    app.run(debug=True)
