"""
Presentation Demo Script for Heart Failure Readmission Predictor
This script demonstrates the model with realistic patient scenarios
"""

import pandas as pd
import joblib
import time

def load_model():
    """Load the trained model"""
    return joblib.load('simple_heart_failure_model.pkl')

def predict_patient(model_package, patient_data, patient_name):
    """Make prediction and display results"""
    model = model_package['model']
    features = model_package['features']
    
    # Convert to DataFrame with correct feature order
    df = pd.DataFrame([patient_data])[features]
    
    prediction_proba = model.predict_proba(df)[0][1]
    
    # Determine risk level
    if prediction_proba >= 0.6:
        risk_level = "HIGH RISK"
        emoji = "🔴"
        recommendation = "Intensive follow-up within 3-5 days"
    elif prediction_proba >= 0.35:
        risk_level = "MEDIUM RISK"
        emoji = "🟡"
        recommendation = "Enhanced monitoring, follow-up within 7-10 days"
    else:
        risk_level = "LOW RISK"
        emoji = "🟢"
        recommendation = "Standard care, follow-up within 2 weeks"
    
    print(f"\n{'='*60}")
    print(f"PATIENT: {patient_name}")
    print(f"{'='*60}")
    print(f"30-Day Readmission Risk: {prediction_proba:.1%}")
    print(f"Risk Level: {emoji} {risk_level}")
    print(f"Recommendation: {recommendation}")
    print(f"{'='*60}")
    
    return prediction_proba

def demo_presentation():
    """Run the presentation demo"""
    print("🏥 HEART FAILURE READMISSION RISK PREDICTOR")
    print("=" * 60)
    print("Global Health Hackathon - Live Demo")
    print("=" * 60)
    
    # Load model
    print("\n📊 Loading trained machine learning model...")
    model_package = load_model()
    print("✅ Model loaded successfully!")
    
    time.sleep(2)
    
    print("\n🎯 DEMONSTRATION WITH REAL PATIENT SCENARIOS")
    print("=" * 60)
    
    # Patient 1: High Risk
    print("\n👨‍⚕️ SCENARIO 1: Elderly patient with multiple comorbidities")
    patient_1 = {
        'Age': 82,
        'Previous_Admissions': 4,
        'Length_of_Stay': 14,
        'Discharge_Disposition_encoded': 2,  # Nursing Facility
        'NT_proBNP': 7500,
        'Ejection_Fraction': 28,
        'Creatinine': 2.3,
        'Sodium': 129,
        'BUN': 42,
        'Systolic_BP': 95
    }
    
    risk_1 = predict_patient(model_package, patient_1, "John D., 82 years old")
    
    print("\n📋 Key Risk Factors:")
    print("• Advanced age (82 years)")
    print("• Multiple previous admissions (4)")
    print("• Extended hospital stay (14 days)")
    print("• Severely reduced ejection fraction (28%)")
    print("• Very elevated NT-proBNP (7,500 pg/mL)")
    print("• Kidney dysfunction (Creatinine 2.3)")
    print("• Hyponatremia (Sodium 129)")
    print("• Discharge to nursing facility")
    
    time.sleep(3)
    
    # Patient 2: Low Risk
    print("\n👩‍⚕️ SCENARIO 2: Younger patient with good response to treatment")
    patient_2 = {
        'Age': 58,
        'Previous_Admissions': 0,
        'Length_of_Stay': 4,
        'Discharge_Disposition_encoded': 1,  # Home
        'NT_proBNP': 1800,
        'Ejection_Fraction': 52,
        'Creatinine': 1.1,
        'Sodium': 141,
        'BUN': 16,
        'Systolic_BP': 125
    }
    
    risk_2 = predict_patient(model_package, patient_2, "Maria S., 58 years old")
    
    print("\n📋 Protective Factors:")
    print("• Younger age (58 years)")
    print("• No previous admissions")
    print("• Short hospital stay (4 days)")
    print("• Preserved ejection fraction (52%)")
    print("• Normal NT-proBNP (1,800 pg/mL)")
    print("• Normal kidney function (Creatinine 1.1)")
    print("• Normal sodium (141)")
    print("• Discharge to home")
    
    time.sleep(3)
    
    # Patient 3: Medium Risk
    print("\n👨‍⚕️ SCENARIO 3: Mixed risk profile requiring careful monitoring")
    patient_3 = {
        'Age': 71,
        'Previous_Admissions': 2,
        'Length_of_Stay': 7,
        'Discharge_Disposition_encoded': 1,  # Home
        'NT_proBNP': 3200,
        'Ejection_Fraction': 42,
        'Creatinine': 1.6,
        'Sodium': 136,
        'BUN': 28,
        'Systolic_BP': 110
    }
    
    risk_3 = predict_patient(model_package, patient_3, "Robert K., 71 years old")
    
    print("\n📋 Mixed Risk Profile:")
    print("• Moderate age (71 years)")
    print("• Some previous admissions (2)")
    print("• Moderate hospital stay (7 days)")
    print("• Mildly reduced ejection fraction (42%)")
    print("• Elevated NT-proBNP (3,200 pg/mL)")
    print("• Mild kidney dysfunction (Creatinine 1.6)")
    print("• Borderline sodium (136)")
    print("• Discharge to home (protective)")
    
    time.sleep(2)
    
    print("\n" + "="*60)
    print("📊 SUMMARY OF PREDICTIONS")
    print("="*60)
    print(f"Patient 1 (High Risk):   {risk_1:.1%} - Intensive intervention needed")
    print(f"Patient 2 (Low Risk):    {risk_2:.1%} - Standard care appropriate")
    print(f"Patient 3 (Medium Risk): {risk_3:.1%} - Enhanced monitoring recommended")
    
    print("\n🎯 CLINICAL IMPACT")
    print("="*60)
    print("✅ Enables risk-stratified discharge planning")
    print("✅ Optimizes resource allocation")
    print("✅ Improves patient outcomes")
    print("✅ Reduces unnecessary readmissions")
    print("✅ Supports clinical decision-making")
    
    print("\n🚀 NEXT STEPS")
    print("="*60)
    print("1. Integration with Electronic Health Records")
    print("2. Real-time alerts for high-risk patients")
    print("3. Mobile app for point-of-care use")
    print("4. Continuous model improvement with new data")
    print("5. Multi-hospital validation study")
    
    print("\n🏆 Thank you for your attention!")
    print("Questions and feedback welcome!")
    print("="*60)

if __name__ == "__main__":
    demo_presentation()