import numpy as np
import pandas as pd

def create_features(df):
    df_comp = df.copy()
    
    df_comp['BMI_Age'] = df_comp['BMI'] * df_comp['Age']
    df_comp['Glucose_BMI'] = df_comp['Glucose'] * df_comp['BMI']
    df_comp['Glucose_Age'] = df_comp['Glucose'] * df_comp['Age']
    df_comp['Insulin_Glucose'] = df_comp['Insulin'] * df_comp['Glucose']
    df_comp['BP_BMI'] = df_comp['BloodPressure'] * df_comp['BMI']
    df_comp['BP_Age'] = df_comp['BloodPressure'] * df_comp['Age']

    df_comp['Glucose_sq'] = df_comp['Glucose'] ** 2
    df_comp['BMI_sq'] = df_comp['BMI'] ** 2
    df_comp['Age_sq'] = df_comp['Age'] ** 2
    df_comp['Insulin_sq'] = df_comp['Insulin'] ** 2

    df_comp['Glucose_BMI_ratio'] = df_comp['Glucose'] / (df_comp['BMI'] + 1)
    df_comp['Insulin_Glucose_ratio'] = df_comp['Insulin'] / (df_comp['Glucose'] + 1)
    df_comp['Age_BMI_ratio'] = df_comp['Age'] / (df_comp['BMI'] + 1)

    df_comp['Chol_Age'] = df_comp['chol'] * df_comp['Age']
    df_comp['Chol_BMI'] = df_comp['chol'] * df_comp['BMI']
    df_comp['Chol_Glucose'] = df_comp['chol'] * df_comp['Glucose']
    df_comp['Chol_BP'] = df_comp['chol'] * df_comp['trestbps']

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

    df_comp['High_Glucose'] = (df_comp['Glucose'] > 140).astype(int)
    df_comp['Very_High_Glucose'] = (df_comp['Glucose'] > 180).astype(int)
    df_comp['High_BMI'] = (df_comp['BMI'] > 30).astype(int)
    df_comp['Obese'] = (df_comp['BMI'] > 35).astype(int)
    df_comp['High_BP'] = (df_comp['BloodPressure'] > 80).astype(int)
    df_comp['High_Age'] = (df_comp['Age'] > 50).astype(int)
    df_comp['High_Insulin'] = (df_comp['Insulin'] > 100).astype(int)
    df_comp['High_Chol'] = (df_comp['chol'] > 200).astype(int)

    df_comp['Risk_Factor_Count'] = (
        df_comp['High_Glucose'] + df_comp['High_BMI'] + 
        df_comp['High_BP'] + df_comp['High_Age'] + df_comp['High_Insulin']
    )

    df_comp['Log_Glucose'] = np.log1p(df_comp['Glucose'])
    df_comp['Log_Insulin'] = np.log1p(df_comp['Insulin'])
    df_comp['Log_BMI'] = np.log1p(df_comp['BMI'])

    return df_comp