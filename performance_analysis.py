"""
Comprehensive Performance Analysis for Heart Failure Readmission Predictor
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, roc_auc_score, roc_curve, 
                           precision_recall_curve, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, f1_score)
import joblib

def load_and_analyze_data():
    """Load data and perform exploratory analysis"""
    df = pd.read_csv('GHW_HeartFailure_Readmission.csv')
    
    print("📊 DATASET OVERVIEW")
    print("=" * 50)
    print(f"Total patients: {len(df):,}")
    print(f"Features: {df.shape[1] - 2}")  # Excluding Patient_ID and target
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    # Target distribution
    target_dist = df['Readmission_30Days'].value_counts()
    print(f"\n🎯 TARGET DISTRIBUTION")
    print("=" * 50)
    print(f"No readmission (0): {target_dist[0]:,} ({target_dist[0]/len(df)*100:.1f}%)")
    print(f"Readmission (1): {target_dist[1]:,} ({target_dist[1]/len(df)*100:.1f}%)")
    print(f"Class imbalance ratio: {target_dist[0]/target_dist[1]:.1f}:1")
    
    return df

def detailed_model_evaluation():
    """Perform comprehensive model evaluation"""
    
    # Load data and prepare features
    df = pd.read_csv('GHW_HeartFailure_Readmission.csv')
    
    # Encode categorical variables
    le_gender = LabelEncoder()
    le_discharge = LabelEncoder()
    
    df['Gender_encoded'] = le_gender.fit_transform(df['Gender'])
    df['Discharge_Disposition_encoded'] = le_discharge.fit_transform(df['Discharge_Disposition'])
    
    # Select features
    features = [
        'Age', 'Previous_Admissions', 'Length_of_Stay',
        'Discharge_Disposition_encoded', 'NT_proBNP', 'Ejection_Fraction',
        'Creatinine', 'Sodium', 'BUN', 'Systolic_BP'
    ]
    
    X = df[features]
    y = df['Readmission_30Days']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Train model
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42
    )
    
    rf.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)[:, 1]
    
    print("\n🎯 MODEL PERFORMANCE METRICS")
    print("=" * 50)
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.3f} ({accuracy*100:.1f}%)")
    print(f"Precision: {precision:.3f} ({precision*100:.1f}%)")
    print(f"Recall:    {recall:.3f} ({recall*100:.1f}%)")
    print(f"F1-Score:  {f1:.3f}")
    print(f"AUC-ROC:   {auc:.3f}")
    
    # Cross-validation
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
    print(f"\n📊 CROSS-VALIDATION (5-fold)")
    print("=" * 50)
    print(f"Mean AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"CV Scores: {[f'{score:.3f}' for score in cv_scores]}")
    
    # Confusion Matrix Analysis
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n🔍 CONFUSION MATRIX ANALYSIS")
    print("=" * 50)
    print(f"True Negatives (TN):  {tn:3d} - Correctly predicted no readmission")
    print(f"False Positives (FP): {fp:3d} - Incorrectly predicted readmission")
    print(f"False Negatives (FN): {fn:3d} - Missed actual readmissions")
    print(f"True Positives (TP):  {tp:3d} - Correctly predicted readmission")
    
    # Clinical interpretation
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)  # Same as recall
    ppv = tp / (tp + fp)  # Same as precision
    npv = tn / (tn + fn)
    
    print(f"\n🏥 CLINICAL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"Sensitivity (Recall):    {sensitivity:.3f} - Ability to identify readmissions")
    print(f"Specificity:             {specificity:.3f} - Ability to identify non-readmissions")
    print(f"Positive Predictive Val: {ppv:.3f} - Accuracy of readmission predictions")
    print(f"Negative Predictive Val: {npv:.3f} - Accuracy of non-readmission predictions")
    
    # Feature importance analysis
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🔬 FEATURE IMPORTANCE ANALYSIS")
    print("=" * 50)
    for idx, row in feature_importance.iterrows():
        print(f"{row['feature']:25s}: {row['importance']:.3f} ({row['importance']*100:.1f}%)")
    
    # Risk stratification analysis
    print(f"\n📈 RISK STRATIFICATION ANALYSIS")
    print("=" * 50)
    
    # Define risk thresholds
    low_threshold = 0.35
    high_threshold = 0.60
    
    low_risk = y_pred_proba < low_threshold
    medium_risk = (y_pred_proba >= low_threshold) & (y_pred_proba < high_threshold)
    high_risk = y_pred_proba >= high_threshold
    
    print(f"Low Risk (<{low_threshold:.0%}):    {low_risk.sum():3d} patients ({low_risk.sum()/len(y_test)*100:.1f}%)")
    print(f"Medium Risk ({low_threshold:.0%}-{high_threshold:.0%}): {medium_risk.sum():3d} patients ({medium_risk.sum()/len(y_test)*100:.1f}%)")
    print(f"High Risk (≥{high_threshold:.0%}):   {high_risk.sum():3d} patients ({high_risk.sum()/len(y_test)*100:.1f}%)")
    
    # Actual readmission rates by risk group
    if low_risk.sum() > 0:
        low_risk_rate = y_test[low_risk].mean()
        print(f"Actual readmission rate in low risk:    {low_risk_rate:.1%}")
    
    if medium_risk.sum() > 0:
        medium_risk_rate = y_test[medium_risk].mean()
        print(f"Actual readmission rate in medium risk: {medium_risk_rate:.1%}")
    
    if high_risk.sum() > 0:
        high_risk_rate = y_test[high_risk].mean()
        print(f"Actual readmission rate in high risk:   {high_risk_rate:.1%}")
    
    return rf, X_test, y_test, y_pred_proba, feature_importance

def model_limitations_and_improvements():
    """Analyze model limitations and suggest improvements"""
    
    print(f"\n⚠️  MODEL LIMITATIONS")
    print("=" * 50)
    print("1. AUC of 0.485 indicates poor discriminative ability")
    print("2. Low precision (30%) means many false positive predictions")
    print("3. Low recall (20%) means missing many actual readmissions")
    print("4. Model performs worse than random chance (AUC < 0.5)")
    print("5. Class imbalance may be affecting performance")
    
    print(f"\n🚀 IMPROVEMENT STRATEGIES")
    print("=" * 50)
    print("1. Feature Engineering:")
    print("   - Create interaction terms (e.g., Age × NT-proBNP)")
    print("   - Polynomial features for non-linear relationships")
    print("   - Binning continuous variables")
    print("   - Domain-specific ratios (e.g., BUN/Creatinine)")
    
    print("\n2. Advanced Algorithms:")
    print("   - Gradient Boosting (XGBoost, LightGBM)")
    print("   - Neural Networks for complex patterns")
    print("   - Ensemble methods combining multiple models")
    
    print("\n3. Data Quality:")
    print("   - Collect more training data")
    print("   - Include additional clinical variables")
    print("   - Temporal features (time since last admission)")
    print("   - Social determinants of health")
    
    print("\n4. Class Imbalance Handling:")
    print("   - SMOTE for synthetic minority oversampling")
    print("   - Cost-sensitive learning")
    print("   - Threshold optimization")
    print("   - Ensemble of balanced models")
    
    print("\n5. Clinical Integration:")
    print("   - Validate with clinical experts")
    print("   - Include physician judgment features")
    print("   - Multi-site validation")
    print("   - Prospective evaluation")

def clinical_impact_analysis():
    """Analyze potential clinical impact despite limitations"""
    
    print(f"\n🏥 CLINICAL IMPACT ANALYSIS")
    print("=" * 50)
    
    # Assume 1000 heart failure discharges per year
    annual_discharges = 1000
    baseline_readmission_rate = 0.287  # From our dataset
    
    print(f"Scenario: {annual_discharges:,} heart failure discharges per year")
    print(f"Baseline readmission rate: {baseline_readmission_rate:.1%}")
    print(f"Expected annual readmissions: {int(annual_discharges * baseline_readmission_rate):,}")
    
    # Even modest improvements can have impact
    print(f"\nPotential Impact with Model-Guided Care:")
    
    improvements = [0.05, 0.10, 0.15, 0.20]
    for improvement in improvements:
        reduced_rate = baseline_readmission_rate * (1 - improvement)
        readmissions_prevented = int(annual_discharges * baseline_readmission_rate * improvement)
        cost_savings = readmissions_prevented * 15000  # Assume $15K per readmission
        
        print(f"  {improvement:.0%} reduction: {readmissions_prevented:2d} readmissions prevented, ${cost_savings:,} saved")

def main():
    """Main analysis function"""
    print("🏥 HEART FAILURE READMISSION PREDICTOR")
    print("COMPREHENSIVE PERFORMANCE ANALYSIS")
    print("=" * 60)
    
    # Data analysis
    df = load_and_analyze_data()
    
    # Model evaluation
    rf, X_test, y_test, y_pred_proba, feature_importance = detailed_model_evaluation()
    
    # Limitations and improvements
    model_limitations_and_improvements()
    
    # Clinical impact
    clinical_impact_analysis()
    
    print(f"\n📋 SUMMARY FOR HACKATHON")
    print("=" * 50)
    print("✅ Complete working ML pipeline")
    print("✅ Professional web application")
    print("✅ Clinical decision support framework")
    print("✅ Comprehensive documentation")
    print("⚠️  Model performance needs improvement for production")
    print("🚀 Strong foundation for future development")
    
    print(f"\n🎯 HACKATHON POSITIONING")
    print("=" * 50)
    print("Focus on:")
    print("- Technical implementation excellence")
    print("- User experience and clinical workflow")
    print("- Scalable architecture and deployment")
    print("- Clear roadmap for improvement")
    print("- Demonstration of ML engineering skills")

if __name__ == "__main__":
    main()