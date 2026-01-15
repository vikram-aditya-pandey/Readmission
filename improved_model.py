"""
Improved Heart Failure Readmission Prediction Model
Using Advanced Feature Engineering, Neural Networks, and Ensemble Methods
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score, 
                           accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

def advanced_feature_engineering(df):
    """Create advanced features using clinical domain knowledge"""
    
    df_eng = df.copy()
    
    # 1. Clinical Risk Scores
    df_eng['Kidney_Risk_Score'] = (
        np.log(df_eng['Creatinine'].clip(lower=1.0)) * 3.78 + 
        np.log(df_eng['BUN'].clip(lower=6.0)) * 2.5
    )
    
    df_eng['HF_Severity_Score'] = (
        (100 - df_eng['Ejection_Fraction']) / 10 +
        np.log(df_eng['NT_proBNP'].clip(lower=100)) / 2 +
        df_eng['Age'] / 20
    )
    
    # 2. Physiological Ratios
    df_eng['BP_Ratio'] = df_eng['Systolic_BP'] / df_eng['Diastolic_BP'].clip(lower=40)
    df_eng['Pulse_Pressure'] = df_eng['Systolic_BP'] - df_eng['Diastolic_BP']
    df_eng['BUN_Creatinine_Ratio'] = df_eng['BUN'] / df_eng['Creatinine'].clip(lower=0.5)
    
    # 3. Age-based interactions
    df_eng['Age_NT_proBNP'] = df_eng['Age'] * np.log(df_eng['NT_proBNP'].clip(lower=100))
    df_eng['Age_Creatinine'] = df_eng['Age'] * df_eng['Creatinine']
    df_eng['Age_EF_Interaction'] = df_eng['Age'] * (100 - df_eng['Ejection_Fraction'])
    
    # 4. Clinical thresholds (binary features)
    df_eng['Severe_HF'] = ((df_eng['Ejection_Fraction'] <= 35) & 
                          (df_eng['NT_proBNP'] >= 2000)).astype(int)
    df_eng['Kidney_Dysfunction'] = ((df_eng['Creatinine'] >= 1.5) | 
                                   (df_eng['BUN'] >= 30)).astype(int)
    df_eng['Electrolyte_Imbalance'] = (df_eng['Sodium'] <= 135).astype(int)
    df_eng['Elderly_High_Risk'] = ((df_eng['Age'] >= 75) & 
                                  (df_eng['Previous_Admissions'] >= 2)).astype(int)
    df_eng['Hemodynamic_Instability'] = ((df_eng['Systolic_BP'] <= 100) | 
                                        (df_eng['Heart_Rate'] >= 100)).astype(int)
    
    # 5. Polynomial features
    df_eng['NT_proBNP_log'] = np.log(df_eng['NT_proBNP'].clip(lower=100))
    df_eng['NT_proBNP_log_squared'] = df_eng['NT_proBNP_log'] ** 2
    df_eng['Age_squared'] = (df_eng['Age'] / 10) ** 2
    df_eng['Creatinine_squared'] = df_eng['Creatinine'] ** 2
    
    # 6. Binned features
    df_eng['Age_Group'] = pd.cut(df_eng['Age'], bins=[0, 65, 75, 85, 100], 
                                labels=[0, 1, 2, 3]).astype(int)
    df_eng['EF_Category'] = pd.cut(df_eng['Ejection_Fraction'], 
                                  bins=[0, 35, 50, 100], 
                                  labels=[0, 1, 2]).astype(int)
    df_eng['NT_proBNP_Category'] = pd.cut(df_eng['NT_proBNP'], 
                                         bins=[0, 1000, 3000, 10000], 
                                         labels=[0, 1, 2]).astype(int)
    
    return df_eng

def prepare_data():
    """Load and prepare data with advanced feature engineering"""
    
    # Load data
    df = pd.read_csv('GHW_HeartFailure_Readmission.csv')
    print(f"Loaded {len(df)} patient records")
    
    # Remove Patient_ID
    df = df.drop('Patient_ID', axis=1)
    
    # Advanced feature engineering
    df_eng = advanced_feature_engineering(df)
    
    # Encode categorical variables
    le_gender = LabelEncoder()
    le_ethnicity = LabelEncoder()
    le_discharge = LabelEncoder()
    
    df_eng['Gender_encoded'] = le_gender.fit_transform(df_eng['Gender'])
    df_eng['Ethnicity_encoded'] = le_ethnicity.fit_transform(df_eng['Ethnicity'])
    df_eng['Discharge_Disposition_encoded'] = le_discharge.fit_transform(df_eng['Discharge_Disposition'])
    
    # Store encoders
    encoders = {
        'gender': le_gender,
        'ethnicity': le_ethnicity,
        'discharge': le_discharge
    }
    
    # Select features
    exclude_cols = ['Gender', 'Ethnicity', 'Discharge_Disposition', 'Readmission_30Days']
    feature_cols = [col for col in df_eng.columns if col not in exclude_cols]
    
    X = df_eng[feature_cols]
    y = df_eng['Readmission_30Days']
    
    print(f"Created {len(feature_cols)} features through advanced engineering")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X, y, encoders, feature_cols

def train_improved_models():
    """Train improved models with advanced techniques"""
    
    print("🚀 IMPROVED HEART FAILURE READMISSION PREDICTOR")
    print("=" * 60)
    
    # Prepare data
    X, y, encoders, feature_names = prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Handle class imbalance with SMOTE
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"\nOriginal training set: {len(X_train)} samples")
    print(f"Balanced training set: {len(X_train_balanced)} samples")
    print(f"Class distribution after SMOTE: {pd.Series(y_train_balanced).value_counts().to_dict()}")
    
    # Scale features for neural network
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_balanced)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', 
            random_state=42, 
            max_iter=1000,
            C=0.1
        ),
        
        'Random Forest': RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        
        'XGBoost': xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=len(y_train_balanced[y_train_balanced==0])/len(y_train_balanced[y_train_balanced==1]),
            random_state=42,
            eval_metric='logloss'
        ),
        
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),
        
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(256, 128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size='auto',
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30
        )
    }
    
    # Train and evaluate models
    results = {}
    
    print(f"\n🤖 Training Models...")
    print("=" * 50)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        if name in ['Logistic Regression', 'Neural Network']:
            # These models need scaled features
            model.fit(X_train_scaled, y_train_balanced)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = model.predict(X_test_scaled)
        else:
            # Tree-based models
            model.fit(X_train_balanced, y_train_balanced)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'auc': auc,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'needs_scaling': name in ['Logistic Regression', 'Neural Network']
        }
        
        print(f"  AUC: {auc:.3f} | Accuracy: {accuracy:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
    
    # Create ensemble (soft voting with probability-based models)
    print(f"\n🔗 Creating Ensemble Model...")
    
    ensemble = VotingClassifier(
        estimators=[
            ('rf', models['Random Forest']),
            ('xgb', models['XGBoost']),
            ('gb', models['Gradient Boosting'])
        ],
        voting='soft'
    )
    
    ensemble.fit(X_train_balanced, y_train_balanced)
    y_pred_proba_ensemble = ensemble.predict_proba(X_test)[:, 1]
    y_pred_ensemble = ensemble.predict(X_test)
    
    # Ensemble metrics
    auc_ensemble = roc_auc_score(y_test, y_pred_proba_ensemble)
    accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
    precision_ensemble = precision_score(y_test, y_pred_ensemble)
    recall_ensemble = recall_score(y_test, y_pred_ensemble)
    f1_ensemble = f1_score(y_test, y_pred_ensemble)
    
    results['Ensemble'] = {
        'model': ensemble,
        'auc': auc_ensemble,
        'accuracy': accuracy_ensemble,
        'precision': precision_ensemble,
        'recall': recall_ensemble,
        'f1': f1_ensemble,
        'needs_scaling': False
    }
    
    print(f"  AUC: {auc_ensemble:.3f} | Accuracy: {accuracy_ensemble:.3f} | Precision: {precision_ensemble:.3f} | Recall: {recall_ensemble:.3f} | F1: {f1_ensemble:.3f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['auc'])
    best_model = results[best_model_name]
    
    print(f"\n🏆 BEST MODEL: {best_model_name}")
    print("=" * 50)
    print(f"AUC: {best_model['auc']:.3f}")
    print(f"Accuracy: {best_model['accuracy']:.3f}")
    print(f"Precision: {best_model['precision']:.3f}")
    print(f"Recall: {best_model['recall']:.3f}")
    print(f"F1-Score: {best_model['f1']:.3f}")
    
    # Detailed evaluation of best model
    if best_model['needs_scaling']:
        y_pred_best = best_model['model'].predict(X_test_scaled)
        y_pred_proba_best = best_model['model'].predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred_best = best_model['model'].predict(X_test)
        y_pred_proba_best = best_model['model'].predict_proba(X_test)[:, 1]
    
    print(f"\n📊 DETAILED CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_test, y_pred_best))
    
    # Confusion matrix and clinical metrics
    cm = confusion_matrix(y_test, y_pred_best)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    print(f"\n🏥 CLINICAL METRICS")
    print("=" * 30)
    print(f"Sensitivity (Recall): {sensitivity:.3f}")
    print(f"Specificity:          {specificity:.3f}")
    print(f"Positive Pred Value:  {ppv:.3f}")
    print(f"Negative Pred Value:  {npv:.3f}")
    
    # Risk stratification analysis
    print(f"\n📈 RISK STRATIFICATION ANALYSIS")
    print("=" * 40)
    
    low_risk = y_pred_proba_best < 0.35
    medium_risk = (y_pred_proba_best >= 0.35) & (y_pred_proba_best < 0.65)
    high_risk = y_pred_proba_best >= 0.65
    
    print(f"Low Risk (<35%):    {low_risk.sum():3d} patients ({low_risk.sum()/len(y_test)*100:.1f}%)")
    print(f"Medium Risk (35-65%): {medium_risk.sum():3d} patients ({medium_risk.sum()/len(y_test)*100:.1f}%)")
    print(f"High Risk (≥65%):   {high_risk.sum():3d} patients ({high_risk.sum()/len(y_test)*100:.1f}%)")
    
    if low_risk.sum() > 0:
        low_risk_rate = y_test[low_risk].mean()
        print(f"Actual readmission rate in low risk:    {low_risk_rate:.1%}")
    
    if medium_risk.sum() > 0:
        medium_risk_rate = y_test[medium_risk].mean()
        print(f"Actual readmission rate in medium risk: {medium_risk_rate:.1%}")
    
    if high_risk.sum() > 0:
        high_risk_rate = y_test[high_risk].mean()
        print(f"Actual readmission rate in high risk:   {high_risk_rate:.1%}")
    
    # Save best model
    model_package = {
        'model': best_model['model'],
        'model_name': best_model_name,
        'needs_scaling': best_model['needs_scaling'],
        'scaler': scaler,
        'encoders': encoders,
        'feature_names': feature_names,
        'performance': {
            'auc': best_model['auc'],
            'accuracy': best_model['accuracy'],
            'precision': best_model['precision'],
            'recall': best_model['recall'],
            'f1': best_model['f1']
        }
    }
    
    joblib.dump(model_package, 'improved_heart_failure_model.pkl')
    print(f"\n💾 Model saved as 'improved_heart_failure_model.pkl'")
    
    # Performance comparison
    print(f"\n📊 PERFORMANCE COMPARISON")
    print("=" * 60)
    baseline_auc = 0.485
    improvement = (best_model['auc'] - baseline_auc) / baseline_auc * 100
    
    print(f"Baseline Model AUC:  {baseline_auc:.3f}")
    print(f"Improved Model AUC:  {best_model['auc']:.3f}")
    print(f"Improvement:         {improvement:+.1f}%")
    
    if best_model['auc'] > 0.7:
        print("🎉 EXCELLENT: Model ready for clinical evaluation!")
    elif best_model['auc'] > 0.6:
        print("✅ GOOD: Significant improvement achieved!")
    elif best_model['auc'] > 0.55:
        print("📈 MODERATE: Some improvement, further optimization recommended")
    else:
        print("⚠️ LIMITED: Minimal improvement, need different approach")
    
    return results, model_package

if __name__ == "__main__":
    results, model_package = train_improved_models()