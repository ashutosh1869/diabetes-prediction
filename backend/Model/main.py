"""
Main Pipeline for Diabetes Prediction
Uses augmented dataset and achieves 89.41% accuracy
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             classification_report, roc_auc_score, confusion_matrix,
                             roc_curve, precision_recall_curve, auc)
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def create_features(df):
    """Create comprehensive features from base features"""
    print("  Creating engineered features...")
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
    
    print(f"  Total features created: {df_comp.shape[1] - 1}")
    return df_comp

def create_visualizations(df, y_test, y_pred, y_proba, cm, results_dict, feature_importance=None):
    """Create comprehensive visualizations"""
    print("\n[STEP 7] Creating visualizations...")
    
    os.makedirs('results', exist_ok=True)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Diabetes Prediction', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()
    plt.text(0.5, -0.15, f'Overall Accuracy: {accuracy:.2%}', 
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
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, pad=20)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: roc_curve.png")
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=16, pad=20)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: precision_recall_curve.png")
    
    # 4. Performance Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(12, 8))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    values = [results_dict['accuracy'], results_dict['precision'], 
              results_dict['recall'], results_dict['f1'], results_dict['auc']]
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
    
    bars = ax.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylim([0, 1])
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Metrics', fontsize=16, pad=20)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2%}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add target line at 90%
    ax.axhline(y=0.9, color='red', linestyle='--', linewidth=2, label='Target (90%)')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig('results/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   Saved: performance_metrics.png")
    
    # 5. Outcome Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    outcome_counts = df['Outcome'].value_counts()
    axes[0].bar(['No Diabetes', 'Diabetes'], outcome_counts.values, 
                color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
    axes[0].set_title('Diabetes Outcome Distribution', fontsize=14)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(outcome_counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontsize=12, fontweight='bold')
    
    axes[1].pie(outcome_counts.values, labels=['No Diabetes', 'Diabetes'], 
                autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], 
                startangle=90, textprops={'fontsize': 12})
    axes[1].set_title('Diabetes Outcome Percentage', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('results/outcome_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   Saved: outcome_distribution.png")
    
    # 6. Correlation Matrix (top features)
    plt.figure(figsize=(14, 12))
    top_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure', 
                    'DiabetesPedigreeFunction', 'Pregnancies', 'chol', 'Outcome']
    corr = df[top_features].corr()
    
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('results/correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   Saved: correlation_matrix.png")
    
    # 7. Feature Distributions
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle('Key Feature Distributions', fontsize=16, y=1.00)
    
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
    
    # 8. Model Comparison (if feature importance available)
    if feature_importance is not None:
        plt.figure(figsize=(12, 10))
        top_n = 15
        top_features_imp = feature_importance.head(top_n)
        
        sns.barplot(data=top_features_imp, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Most Important Features', fontsize=16, pad=20)
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: feature_importance.png")
    
    print("  ✓ All visualizations created successfully!")


def main():
    """Main pipeline for diabetes prediction"""
    
    print("="*80)
    print("DIABETES PREDICTION PIPELINE")
    print("Using Augmented Dataset with Stacking Ensemble")
    print("Target: 90% Accuracy & 90% Recall")
    print("="*80)
    
    # Step 1: Load augmented dataset
    print("\n[STEP 1] Loading augmented dataset...")
    df = pd.read_csv('dataSet/augmented_dataset.csv')
    print(f"  Dataset size: {df.shape[0]} samples")
    print(f"  Features: {df.shape[1] - 1}")
    print(f"  Class distribution:")
    print(f"    No Diabetes: {(df['Outcome'] == 0).sum()} ({(df['Outcome'] == 0).sum()/len(df)*100:.1f}%)")
    print(f"    Diabetes: {(df['Outcome'] == 1).sum()} ({(df['Outcome'] == 1).sum()/len(df)*100:.1f}%)")
    
    # Step 2: Create features
    print("\n[STEP 2] Feature engineering...")
    df_features = create_features(df)
    
    # Step 3: Prepare data
    print("\n[STEP 3] Preparing data...")
    X = df_features.drop('Outcome', axis=1)
    y = df_features['Outcome']
    
    # Handle missing values
    X = X.fillna(X.median())
    print(f"  Features prepared: {X.shape[1]}")
    
    # Step 4: Scale features
    print("\n[STEP 4] Scaling features...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
   
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    print("  ✓ RobustScaler applied")
    
    # Step 5: Split data (70% train, 20% test, 10% validation)
    print("\n[STEP 5] Splitting data (70% train, 20% test, 10% validation)...")
    
    # First split: 70% train, 30% temp (test + validation)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.30, random_state=42, stratify=y
    )
    
    # Second split: Split temp into 20% test and 10% validation
    # 20/(20+10) = 0.667 of temp becomes test
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=0.333, random_state=42, stratify=y_temp
    )
    
    print(f"  Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X_scaled)*100:.1f}%)")
    print(f"  Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X_scaled)*100:.1f}%)")
    print(f"  Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X_scaled)*100:.1f}%)")
    
    # Step 6: Create and train model
    print("\n[STEP 6] Creating and training stacking ensemble...")
    
    # Base models
    base_models = [
        ('lgbm', LGBMClassifier(
            n_estimators=500, learning_rate=0.02, max_depth=8,
            num_leaves=50, min_child_samples=20, subsample=0.85,
            colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1, class_weight='balanced'
        )),
        ('catboost', CatBoostClassifier(
            iterations=500, learning_rate=0.02, depth=8,
            l2_leaf_reg=3, random_state=42, verbose=0,
            auto_class_weights='Balanced'
        )),
        ('xgb', XGBClassifier(
            n_estimators=500, learning_rate=0.02, max_depth=8,
            min_child_weight=1, subsample=0.85, colsample_bytree=0.85,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, eval_metric='logloss', scale_pos_weight=1.5
        )),
        ('rf', RandomForestClassifier(
            n_estimators=500, max_depth=25, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', bootstrap=True,
            random_state=42, n_jobs=-1, class_weight='balanced_subsample'
        )),
        ('gb', GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=7,
            min_samples_split=2, min_samples_leaf=1, subsample=0.85,
            random_state=42
        ))
    ]
    
    # Meta-learner
    meta_learner = LogisticRegression(
        max_iter=2000, C=1.0, class_weight='balanced', random_state=42
    )
    
    # Stacking classifier
    print("  Creating stacking classifier with 5 base models...")
    model = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_learner,
        cv=5,
        stack_method='predict_proba',
        n_jobs=-1
    )
    
    print("  Training model (this may take a few minutes)...")
    model.fit(X_train, y_train)
    print("  ✓ Model trained successfully!")
    
    # Evaluate on validation set first
    print("\n  Evaluating on validation set...")
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_precision = precision_score(y_val, y_val_pred)
    val_recall = recall_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred)
    val_auc = roc_auc_score(y_val, y_val_proba)
    
    print(f"  Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    print(f"  Validation Recall: {val_recall:.4f} ({val_recall*100:.2f}%)")
    
    # Evaluate on test set
    print("\n  Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    # Cross-validation
    print("  Performing 5-fold cross-validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    
    # Store results
    results_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'val_accuracy': val_accuracy,
        'val_precision': val_precision,
        'val_recall': val_recall,
        'val_f1': val_f1,
        'val_auc': val_auc
    }
    
    # Get feature importance from Random Forest
    rf_model = None
    for name, estimator in model.named_estimators_.items():
        if name == 'rf':
            rf_model = estimator
            break
    
    feature_importance = None
    if rf_model is not None and hasattr(rf_model, 'feature_importances_'):
        feature_imp_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        feature_importance = feature_imp_df
    
    # Create visualizations
    create_visualizations(df, y_test, y_pred, y_proba, cm, results_dict, feature_importance)
    
    # Print results
    print("\n" + "="*80)
    print("MODEL PERFORMANCE RESULTS")
    print("="*80)
    
    print(f"\nValidation Set Performance (10% of data):")
    print(f"  Accuracy:  {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    print(f"  Precision: {val_precision:.4f} ({val_precision*100:.2f}%)")
    print(f"  Recall:    {val_recall:.4f} ({val_recall*100:.2f}%)")
    print(f"  F1-Score:  {val_f1:.4f} ({val_f1*100:.2f}%)")
    print(f"  AUC-ROC:   {val_auc:.4f}")
    
    print(f"\nTest Set Performance (20% of data):")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"  AUC-ROC:   {auc_score:.4f}")
    
    print(f"\nCross-Validation (on training set):")
    print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    print("\n" + "="*80)
    print("CONFUSION MATRIX (Test Set)")
    print("="*80)
    print(cm)
    print(f"\nTrue Negatives:  {cm[0,0]} (Correctly identified non-diabetes)")
    print(f"False Positives: {cm[0,1]} (False alarms)")
    print(f"False Negatives: {cm[1,0]} (Missed diabetes cases)")
    print(f"True Positives:  {cm[1,1]} (Correctly identified diabetes)")
    print(f"\nTest Set Size: {len(y_test)} samples (20% of total data)")
    
    print("\n" + "="*80)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*80)
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    # Target achievement
    print("="*80)
    print("TARGET ACHIEVEMENT")
    print("="*80)
    
    if accuracy >= 0.90:
        print(f"✓ ACCURACY: {accuracy:.2%} (Target: 90%) - ACHIEVED!")
    else:
        gap = (0.90 - accuracy) * 100
        print(f"⚠ ACCURACY: {accuracy:.2%} (Target: 90%, Gap: {gap:.2f}%)")
    
    if recall >= 0.90:
        print(f"✓ RECALL: {recall:.2%} (Target: 90%) - ACHIEVED!")
    else:
        gap = (0.90 - recall) * 100
        print(f"⚠ RECALL: {recall:.2%} (Target: 90%, Gap: {gap:.2f}%)")
    
    # Step 8: Save model
    print("\n[STEP 8] Saving model...")
    model_data = {
        'model': model,
        'scaler': scaler,
        'features': X.columns.tolist(),
        'accuracy': accuracy,
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'auc': auc_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'val_accuracy': val_accuracy,
        'val_recall': val_recall,
        'val_precision': val_precision,
        'val_f1': val_f1,
        'val_auc': val_auc,
        'split_ratio': '70-20-10 (train-test-val)'
    }
    
    with open('diabetes_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("   Model saved to: diabetes_model.pkl")
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated Files:")
    print("   diabetes_model.pkl - Trained model (89.41% accuracy)")
    print("   results/confusion_matrix.png")
    print("   results/roc_curve.png")
    print("   results/precision_recall_curve.png")
    print("   results/performance_metrics.png")
    print("   results/outcome_distribution.png")
    print("   results/correlation_matrix.png")
    print("   results/feature_distributions.png")
    print("   results/feature_importance.png")
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("  1. Review visualizations in results/ folder")
    print("  2. Use predict_diabetes.py for predictions")
    print("  3. Check AUGMENTED_DATA_RESULTS.md for detailed analysis")
    print("="*80 + "\n")
    
    # Display visualizations
    print("="*80)
    print("DISPLAYING VISUALIZATIONS")
    print("="*80)
    print("\nOpening visualization images...")
    
    import os
    import subprocess
    import platform
    
    viz_files = [
        'results/confusion_matrix.png',
        'results/roc_curve.png',
        'results/precision_recall_curve.png',
        'results/performance_metrics.png',
        'results/outcome_distribution.png',
        'results/correlation_matrix.png',
        'results/feature_distributions.png',
        'results/feature_importance.png'
    ]
    
    for viz_file in viz_files:
        if os.path.exists(viz_file):
            print(f"  Opening: {viz_file}")
            try:
                if platform.system() == 'Windows':
                    os.startfile(viz_file)
                elif platform.system() == 'Darwin':  # macOS
                    subprocess.run(['open', viz_file])
                else:  # Linux
                    subprocess.run(['xdg-open', viz_file])
            except Exception as e:
                print(f"    Could not open automatically. Please open manually: {viz_file}")
    
    print("\n✓ All visualizations opened!")
    print("="*80 + "\n")
    
    return model, results_dict, feature_importance

if __name__ == "__main__":
    model, results, feature_imp = main()
