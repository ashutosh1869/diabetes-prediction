"""
Diabetes Prediction Script
Uses the best trained model to make predictions on new data
"""

import pandas as pd
import numpy as np
import pickle

def load_model(model_path='diabetes_model.pkl'):
    """Load the trained model"""
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data

def create_features(df):
    """Create the same features used during training"""
    df_comp = df.copy()
    
    # Core interactions
    df_comp['BMI_Age'] = df_comp['BMI'] * df_comp['Age']
    df_comp['Glucose_BMI'] = df_comp['Glucose'] * df_comp['BMI']
    df_comp['Glucose_Age'] = df_comp['Glucose'] * df_comp['Age']
    df_comp['Insulin_Glucose'] = df_comp['Insulin'] * df_comp['Glucose']
    df_comp['BP_BMI'] = df_comp['BloodPressure'] * df_comp['BMI']
    df_comp['BP_Age'] = df_comp['BloodPressure'] * df_comp['Age']
    
    # Polynomial features
    df_comp['Glucose_sq'] = df_comp['Glucose'] ** 2
    df_comp['BMI_sq'] = df_comp['BMI'] ** 2
    df_comp['Age_sq'] = df_comp['Age'] ** 2
    df_comp['Insulin_sq'] = df_comp['Insulin'] ** 2
    
    # Ratios
    df_comp['Glucose_BMI_ratio'] = df_comp['Glucose'] / (df_comp['BMI'] + 1)
    df_comp['Insulin_Glucose_ratio'] = df_comp['Insulin'] / (df_comp['Glucose'] + 1)
    df_comp['Age_BMI_ratio'] = df_comp['Age'] / (df_comp['BMI'] + 1)
    
    # Cholesterol features
    df_comp['Chol_Age'] = df_comp['chol'] * df_comp['Age']
    df_comp['Chol_BMI'] = df_comp['chol'] * df_comp['BMI']
    df_comp['Chol_Glucose'] = df_comp['chol'] * df_comp['Glucose']
    df_comp['Chol_BP'] = df_comp['chol'] * df_comp['trestbps']
    
    # Risk scores
    df_comp['Metabolic_Risk'] = (
        (df_comp['Glucose'] / 100) * 0.35 + 
        (df_comp['BMI'] / 30) * 0.25 + 
        (df_comp['Age'] / 50) * 0.15 +
        df_comp['DiabetesPedigreeFunction'] * 0.15 +
        (df_comp['Pregnancies'] / 10) * 0.10
    )
    
    df_comp['Cardiovascular_Risk'] = (
        (df_comp['BloodPressure'] / 80) * 0.3 +
        (df_comp['chol'] / 200) * 0.3 +
        (df_comp['Age'] / 50) * 0.2 +
        (df_comp['BMI'] / 30) * 0.2
    )
    
    df_comp['Insulin_Resistance'] = df_comp['Insulin'] * df_comp['Glucose'] / 1000
    
    # Binary flags
    df_comp['High_Glucose'] = (df_comp['Glucose'] > 140).astype(int)
    df_comp['Very_High_Glucose'] = (df_comp['Glucose'] > 180).astype(int)
    df_comp['High_BMI'] = (df_comp['BMI'] > 30).astype(int)
    df_comp['Obese'] = (df_comp['BMI'] > 35).astype(int)
    df_comp['High_BP'] = (df_comp['BloodPressure'] > 80).astype(int)
    df_comp['High_Age'] = (df_comp['Age'] > 50).astype(int)
    df_comp['High_Insulin'] = (df_comp['Insulin'] > 100).astype(int)
    df_comp['High_Chol'] = (df_comp['chol'] > 200).astype(int)
    
    # Risk factor count
    df_comp['Risk_Factor_Count'] = (
        df_comp['High_Glucose'] + df_comp['High_BMI'] + 
        df_comp['High_BP'] + df_comp['High_Age'] + df_comp['High_Insulin']
    )
    
    # Log transformations
    df_comp['Log_Glucose'] = np.log1p(df_comp['Glucose'])
    df_comp['Log_Insulin'] = np.log1p(df_comp['Insulin'])
    df_comp['Log_BMI'] = np.log1p(df_comp['BMI'])
    
    return df_comp

def predict_single_patient(patient_data, model_data):
    """
    Predict diabetes for a single patient
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary with patient features:
        - Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
          DiabetesPedigreeFunction, Age, chol, trestbps, thalach, oldpeak
    
    Returns:
    --------
    prediction : int (0 or 1)
    probability : float (0-1)
    risk_level : str
    """
    
    # Convert to DataFrame
    df = pd.DataFrame([patient_data])
    
    # Create features
    df_features = create_features(df)
    
    # Handle missing values
    df_features = df_features.fillna(df_features.median())
    
    # Scale features
    scaler = model_data['scaler']
    X_scaled = scaler.transform(df_features)
    X_scaled = pd.DataFrame(X_scaled, columns=df_features.columns)
    
    # Make prediction
    model = model_data['model']
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]
    
    # Determine risk level
    if probability < 0.3:
        risk_level = "Low Risk"
    elif probability < 0.6:
        risk_level = "Moderate Risk"
    elif probability < 0.8:
        risk_level = "High Risk"
    else:
        risk_level = "Very High Risk"
    
    return prediction, probability, risk_level

def main():
    """Example usage"""
    
    print("="*80)
    print("DIABETES PREDICTION SYSTEM")
    print("Using Augmented Dataset Model (89.41% Accuracy)")
    print("="*80)
    
    # Load model
    print("\nLoading model...")
    model_data = load_model('diabetes_model.pkl')
    print(f"Model loaded successfully!")
    print(f"Model Accuracy: {model_data['accuracy']:.2%}")
    print(f"Model Recall: {model_data['recall']:.2%}")
    
    # Example patient data
    print("\n" + "="*80)
    print("EXAMPLE PREDICTIONS")
    print("="*80)
    
    # Example 1: High risk patient
    patient1 = {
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
    
    prediction1, prob1, risk1 = predict_single_patient(patient1, model_data)
    
    print("\nPatient 1:")
    print(f"  Age: {patient1['Age']}, BMI: {patient1['BMI']}, Glucose: {patient1['Glucose']}")
    print(f"  Prediction: {'DIABETES' if prediction1 == 1 else 'NO DIABETES'}")
    print(f"  Probability: {prob1:.2%}")
    print(f"  Risk Level: {risk1}")
    
    # Example 2: Low risk patient
    patient2 = {
        'Pregnancies': 1,
        'Glucose': 85,
        'BloodPressure': 66,
        'SkinThickness': 29,
        'Insulin': 0,
        'BMI': 26.6,
        'DiabetesPedigreeFunction': 0.351,
        'Age': 31,
        'chol': 180,
        'trestbps': 110,
        'thalach': 170,
        'oldpeak': 0.5
    }
    
    prediction2, prob2, risk2 = predict_single_patient(patient2, model_data)
    
    print("\nPatient 2:")
    print(f"  Age: {patient2['Age']}, BMI: {patient2['BMI']}, Glucose: {patient2['Glucose']}")
    print(f"  Prediction: {'DIABETES' if prediction2 == 1 else 'NO DIABETES'}")
    print(f"  Probability: {prob2:.2%}")
    print(f"  Risk Level: {risk2}")
    
    # Example 3: Moderate risk patient
    patient3 = {
        'Pregnancies': 3,
        'Glucose': 120,
        'BloodPressure': 70,
        'SkinThickness': 30,
        'Insulin': 80,
        'BMI': 28.5,
        'DiabetesPedigreeFunction': 0.450,
        'Age': 42,
        'chol': 200,
        'trestbps': 120,
        'thalach': 160,
        'oldpeak': 1.2
    }
    
    prediction3, prob3, risk3 = predict_single_patient(patient3, model_data)
    
    print("\nPatient 3:")
    print(f"  Age: {patient3['Age']}, BMI: {patient3['BMI']}, Glucose: {patient3['Glucose']}")
    print(f"  Prediction: {'DIABETES' if prediction3 == 1 else 'NO DIABETES'}")
    print(f"  Probability: {prob3:.2%}")
    print(f"  Risk Level: {risk3}")
    
    print("\n" + "="*80)
    print("PREDICTION COMPLETED")
    print("="*80)
    
    print("\nNote: This is a predictive model and should not replace professional medical diagnosis.")
    print("Always consult with healthcare professionals for medical decisions.")

if __name__ == "__main__":
    main()
