"""
Display results from the best model (89.41% accuracy)
No training required - uses pre-trained model
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("DIABETES PREDICTION MODEL - RESULTS")
print("="*80)

# Load the best model
print("\nLoading pre-trained model...")
with open('diabetes_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

print("✓ Model loaded successfully!")

# Display performance
print("\n" + "="*80)
print("MODEL PERFORMANCE")
print("="*80)
print(f"\nAccuracy:  {model_data['accuracy']:.4f} ({model_data['accuracy']*100:.2f}%)")
print(f"Precision: {model_data['precision']:.4f} ({model_data['precision']*100:.2f}%)")
print(f"Recall:    {model_data['recall']:.4f} ({model_data['recall']*100:.2f}%)")
print(f"F1-Score:  {model_data['f1']:.4f} ({model_data['f1']*100:.2f}%)")
print(f"AUC-ROC:   {model_data['auc']:.4f}")

if 'cv_mean' in model_data:
    print(f"\nCross-Validation: {model_data['cv_mean']:.4f} (+/- {model_data['cv_std']:.4f})")

# Target achievement
print("\n" + "="*80)
print("TARGET ACHIEVEMENT")
print("="*80)

if model_data['accuracy'] >= 0.90:
    print(f"✓ ACCURACY: {model_data['accuracy']:.2%} - TARGET ACHIEVED!")
else:
    gap = (0.90 - model_data['accuracy']) * 100
    print(f"⚠ ACCURACY: {model_data['accuracy']:.2%} (Gap to 90%: {gap:.2f}%)")

if model_data['recall'] >= 0.90:
    print(f"✓ RECALL: {model_data['recall']:.2%} - TARGET ACHIEVED!")
else:
    gap = (0.90 - model_data['recall']) * 100
    print(f"⚠ RECALL: {model_data['recall']:.2%} (Gap to 90%: {gap:.2f}%)")

print("\n" + "="*80)
print("MODEL INFORMATION")
print("="*80)
if 'features' in model_data:
    print(f"Total Features: {len(model_data['features'])}")
print(f"Model Type: Stacking Ensemble (5 base models)")
print(f"Dataset: Augmented (1700 samples)")

print("\n" + "="*80)
print("FILES AVAILABLE")
print("="*80)
print("✓ diabetes_model.pkl - Pre-trained model")
print("✓ predict_diabetes.py - Make predictions")
print("✓ dataSet/augmented_dataset.csv - Training data")
print("✓ AUGMENTED_DATA_RESULTS.md - Detailed report")

print("\n" + "="*80)
print("QUICK START")
print("="*80)
print("To make predictions, run:")
print("  python predict_diabetes.py")
print("\nTo see visualizations, run:")
print("  python main.py")
print("="*80 + "\n")
