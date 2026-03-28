from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask_cors import CORS
features_list = joblib.load("model/features.pkl")


# Initialize app
app = Flask(__name__)
CORS(app)

# Load model & scaler
model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Home route
@app.route("/")
def home():
    return "Liver Disease Prediction API Running"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        print("📥 Incoming data:", data)

        # Extract and validate inputs
        values = [
            data.get('Age'),
            data.get('Gender'),
            data.get('Total_Bilirubin'),
            data.get('Direct_Bilirubin'),
            data.get('Alkaline_Phosphotase'),
            data.get('Alamine_Aminotransferase'),
            data.get('Aspartate_Aminotransferase'),
            data.get('Total_Proteins'),
            data.get('Albumin'),
            data.get('Albumin_and_Globulin_Ratio')
        ]

        # Check for missing values
        if any(v is None for v in values):
            return jsonify({"error": "❌ Missing input values"}), 400

        # Convert to float
        try:
            # Create full input dictionary
            input_dict = {
                'Age': float(data['Age']),
                'Gender': float(data['Gender']),
                'Total_Bilirubin': float(data['Total_Bilirubin']),
                'Direct_Bilirubin': float(data['Direct_Bilirubin']),
                'Alkaline_Phosphotase': float(data['Alkaline_Phosphotase']),
                'Alamine_Aminotransferase': float(data['Alamine_Aminotransferase']),
                'Aspartate_Aminotransferase': float(data['Aspartate_Aminotransferase']),
                'Total_Proteins': float(data['Total_Proteins']),
                'Albumin': float(data['Albumin']),
                'Albumin_and_Globulin_Ratio': float(data['Albumin_and_Globulin_Ratio'])
            }

            # 🔥 SELECT ONLY TRAINED FEATURES
            features = np.array([input_dict[f] for f in features_list]).reshape(1, -1)

            print("Using features:", features_list)
            print("Feature shape:", features.shape)
        except:
            return jsonify({"error": "❌ Invalid data format"}), 400

        # Debug logs
        print("📊 Feature shape:", features.shape)
        print("🧠 Scaler expects:", scaler.n_features_in_)

        # Scale features
        features = scaler.transform(features)

        # Predict
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        print("✅ Prediction:", prediction, "Probability:", probability)

        return jsonify({
            "prediction": int(prediction),
            "probability": float(probability)
        })

    except Exception as e:
        print("🔥 ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


# Run server
if __name__ == "__main__":
    app.run(debug=True)