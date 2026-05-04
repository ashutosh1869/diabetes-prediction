import pickle
import pandas as pd
from feature_engineering import create_features

# Load model data
model_data = pickle.load(open("diabetes_model.pkl", "rb"))

model = model_data['model']
scaler = model_data['scaler']
features = model_data['features']

# Sample input
data = {
    'Pregnancies': 6,
    'Glucose': 148,
    'BloodPressure': 72,
    'SkinThickness': 35,
    'Insulin': 0,
    'BMI': 33.6,
    'DiabetesPedigreeFunction': 0.627,
    'Age': 50,
    'chol': 240,
    'trestbps': 130,
    'thalach': 150,
    'oldpeak': 2.3
}

df = pd.DataFrame([data])

df = create_features(df)
df = df.reindex(columns=features, fill_value=0)

df_scaled = scaler.transform(df)

pred = model.predict(df_scaled)[0]
prob = model.predict_proba(df_scaled)[0][1]

print("Prediction:", "Diabetic" if pred == 1 else "Not Diabetic")
print("Confidence:", prob)