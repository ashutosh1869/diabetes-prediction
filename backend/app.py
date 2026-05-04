from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
from feature_engineering import create_features
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# Load model once (on startup)
model_data = pickle.load(open("diabetes_model.pkl", "rb"))

model = model_data['model']
scaler = model_data['scaler']
features = model_data['features']

@app.route("/")
def home():
    return "Diabetes Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Convert input to DataFrame
        df = pd.DataFrame([data])

        # Feature engineering
        df = create_features(df)

        # Ensure same feature order
        df = df.reindex(columns=features, fill_value=0)

        # Scaling
        df_scaled = scaler.transform(df)

        # Prediction
        pred = model.predict(df_scaled)[0]
        prob = model.predict_proba(df_scaled)[0][1]

        return jsonify({
            "prediction": "Diabetic" if pred == 1 else "Not Diabetic",
            "confidence": round(prob * 100, 2)
        })

    except Exception as e:
        print("ERROR:", str(e))   # 👈 MUST ADD
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)