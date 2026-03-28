from flask import Flask, request, jsonify
from flask_cors import CORS   # 👈 ADD THIS
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)  # 👈 ADD THIS (this fixes everything)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model", "model.pkl")
features_path = os.path.join(BASE_DIR, "model", "features.pkl")

model = joblib.load(model_path)
features = joblib.load(features_path)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    input_data = [data[feature] for feature in features]
    input_array = np.array([input_data])

    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]

    return jsonify({
        "prediction": int(prediction),
        "probability": float(probability)
    })


if __name__ == "__main__":
    app.run(debug=True)