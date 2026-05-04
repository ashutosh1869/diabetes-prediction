"""
Generate Updated Visualizations for 70-20-10 Split
Uses the trained model to create accurate graphs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import pickle
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_model_and_data():
    """Load model and recreate test data"""
    print("Loading model and data...")
    
    # Load model
    with open('diabetes_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    # Load dataset
    df = pd.read_csv('dataSet/augmented_dataset.csv')
    
    return model_data, df

def create_features(df):
    """Create the same features as in training"""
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

def recreate_test_data(df, model_data):
    """Recreate the exact test split used in training"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import RobustScaler
    
    # Create features
    df_features = create_features(df)
    X = df_features.drop('Outcome', axis=1)
    y = df_features['Outcome']
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Scale features
    scaler = model_data['scaler']
    X_scaled = scaler.transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Recreate the exact same split (70-20-10)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.30, random_state=42, stratify=y
    )
    
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=0.333, random_state=42, stratify=y_temp
    )
    
    return X_test, y_test, X_val, y_val

def generate_visualizations(model_data, df, X_test, y_test):
    """Generate all visualizations with actual test data"""
    
    print("Generating visualizations...")
    os.makedirs('results', exist_ok=True)
    
    model = model_data['model']
    
    # Make predictions on actual test data
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Test Set Results:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  Test samples: {len(y_test)}")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Diabetes Prediction\n70-20-10 Split (Test Set)', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.text(0.5, -0.15, f'Test Accuracy: {accuracy:.2%} | Test Set: {len(y_test)} samples',
             ha='center', transform=plt.gca().transAxes, fontsize=12)
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: confusion_matrix.png")
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - 70-20-10 Split', fontsize=16, pad=20)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: roc_curve.png")
    
    # 3. Precision-Recall Curve
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall_vals, precision_vals, color='blue', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve - 70-20-10 Split', fontsize=16, pad=20)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: precision_recall_curve.png")
    
    # 4. Performance Metrics
    fig, ax = plt.subplots(figsize=(12, 8))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    values = [accuracy, precision, recall, f1, auc_score]
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
    
    bars = ax.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylim([0, 1])
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Metrics - 70-20-10 Split', fontsize=16, pad=20)
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2%}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.axhline(y=0.9, color='red', linestyle='--', linewidth=2, label='Target (90%)')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig('results/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: performance_metrics.png")
    
    # 5. Outcome Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    outcome_counts = df['Outcome'].value_counts()
    axes[0].bar(['No Diabetes', 'Diabetes'], outcome_counts.values,
                color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
    axes[0].set_title('Dataset Distribution (1700 samples)', fontsize=14)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(outcome_counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontsize=12, fontweight='bold')
    
    axes[1].pie(outcome_counts.values, labels=['No Diabetes', 'Diabetes'],
                autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                startangle=90, textprops={'fontsize': 12})
    axes[1].set_title('Class Distribution', fontsize=14)
    
    plt.suptitle('Augmented Dataset - 70-20-10 Split', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/outcome_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: outcome_distribution.png")
    
    # 6. Correlation Matrix
    plt.figure(figsize=(14, 12))
    top_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure',
                    'DiabetesPedigreeFunction', 'Pregnancies', 'chol', 'Outcome']
    corr = df[top_features].corr()
    
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix - Augmented Dataset', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('results/correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: correlation_matrix.png")
    
    # 7. Feature Distributions
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle('Key Feature Distributions - Augmented Dataset', fontsize=16, y=1.00)
    
    key_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure',
                    'DiabetesPedigreeFunction', 'Pregnancies', 'chol', 'trestbps']
    
    for idx, feature in enumerate(key_features):
        row = idx // 3
        col = idx % 3
        
        axes[row, col].hist(df[feature], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        axes[row, col].set_title(feature, fontsize=12)
        axes[row, col].set_xlabel('Value', fontsize=10)
        axes[row, col].set_ylabel('Frequency', fontsize=10)
        axes[row, col].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: feature_distributions.png")
    
    # 8. Feature Importance (if available)
    try:
        # Try to get feature importance from Random Forest
        rf_model = None
        for name, estimator in model.named_estimators_.items():
            if 'rf' in name.lower():
                rf_model = estimator
                break
        
        if rf_model and hasattr(rf_model, 'feature_importances_'):
            feature_names = model_data['features']
            feature_imp_df = pd.DataFrame({
                'feature': feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False).head(15)
            
            plt.figure(figsize=(12, 10))
            sns.barplot(data=feature_imp_df, x='importance', y='feature', palette='viridis')
            plt.title('Top 15 Most Important Features - 70-20-10 Split', fontsize=16, pad=20)
            plt.xlabel('Importance Score', fontsize=12)
            plt.ylabel('Feature', fontsize=12)
            plt.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✓ Saved: feature_importance.png")
    except Exception as e:
        print(f"  Note: Could not generate feature importance: {e}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc_score,
        'confusion_matrix': cm,
        'test_samples': len(y_test)
    }

def main():
    """Main function"""
    
    print("="*80)
    print("GENERATING UPDATED VISUALIZATIONS")
    print("70-20-10 Split with Actual Test Data")
    print("="*80)
    
    # Load model and data
    model_data, df = load_model_and_data()
    
    # Recreate test data
    X_test, y_test, X_val, y_val = recreate_test_data(df, model_data)
    
    print(f"\nData Split Verification:")
    print(f"  Total dataset: {len(df)} samples")
    print(f"  Test set: {len(y_test)} samples ({len(y_test)/len(df)*100:.1f}%)")
    print(f"  Validation set: {len(y_val)} samples ({len(y_val)/len(df)*100:.1f}%)")
    
    # Generate visualizations
    results = generate_visualizations(model_data, df, X_test, y_test)
    
    print("\n" + "="*80)
    print("UPDATED RESULTS SUMMARY")
    print("="*80)
    print(f"Test Set Performance ({results['test_samples']} samples):")
    print(f"  Accuracy:  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Precision: {results['precision']:.4f} ({results['precision']*100:.2f}%)")
    print(f"  Recall:    {results['recall']:.4f} ({results['recall']*100:.2f}%)")
    print(f"  F1-Score:  {results['f1']:.4f} ({results['f1']*100:.2f}%)")
    print(f"  AUC-ROC:   {results['auc']:.4f}")
    
    cm = results['confusion_matrix']
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0,0]}")
    print(f"  False Positives: {cm[0,1]}")
    print(f"  False Negatives: {cm[1,0]}")
    print(f"  True Positives:  {cm[1,1]}")
    
    print("\n" + "="*80)
    print("VISUALIZATIONS UPDATED!")
    print("="*80)
    print("Generated files:")
    print("  ✓ results/confusion_matrix.png")
    print("  ✓ results/roc_curve.png")
    print("  ✓ results/precision_recall_curve.png")
    print("  ✓ results/performance_metrics.png")
    print("  ✓ results/outcome_distribution.png")
    print("  ✓ results/correlation_matrix.png")
    print("  ✓ results/feature_distributions.png")
    print("  ✓ results/feature_importance.png")
    print("\nAll graphs now reflect the 70-20-10 split!")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()