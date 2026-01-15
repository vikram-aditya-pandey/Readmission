import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Advanced Heart Failure Readmission Predictor",
    page_icon="❤️",
    layout="wide"
)

@st.cache_data
def load_model():
    """Load the improved model"""
    try:
        model_package = joblib.load('improved_heart_failure_model.pkl')
        return model_package
    except FileNotFoundError:
        st.error("Improved model not found. Please run improved_model.py first.")
        return None

def advanced_feature_engineering(patient_data):
    """Apply the same feature engineering as in training"""
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame([patient_data])
    
    # 1. Clinical Risk Scores
    df['Kidney_Risk_Score'] = (
        np.log(df['Creatinine'].clip(lower=1.0)) * 3.78 + 
        np.log(df['BUN'].clip(lower=6.0)) * 2.5
    )
    
    df['HF_Severity_Score'] = (
        (100 - df['Ejection_Fraction']) / 10 +
        np.log(df['NT_proBNP'].clip(lower=100)) / 2 +
        df['Age'] / 20
    )
    
    # 2. Physiological Ratios
    df['BP_Ratio'] = df['Systolic_BP'] / df['Diastolic_BP'].clip(lower=40)
    df['Pulse_Pressure'] = df['Systolic_BP'] - df['Diastolic_BP']
    df['BUN_Creatinine_Ratio'] = df['BUN'] / df['Creatinine'].clip(lower=0.5)
    
    # 3. Age-based interactions
    df['Age_NT_proBNP'] = df['Age'] * np.log(df['NT_proBNP'].clip(lower=100))
    df['Age_Creatinine'] = df['Age'] * df['Creatinine']
    df['Age_EF_Interaction'] = df['Age'] * (100 - df['Ejection_Fraction'])
    
    # 4. Clinical thresholds (binary features)
    df['Severe_HF'] = ((df['Ejection_Fraction'] <= 35) & 
                      (df['NT_proBNP'] >= 2000)).astype(int)
    df['Kidney_Dysfunction'] = ((df['Creatinine'] >= 1.5) | 
                               (df['BUN'] >= 30)).astype(int)
    df['Electrolyte_Imbalance'] = (df['Sodium'] <= 135).astype(int)
    df['Elderly_High_Risk'] = ((df['Age'] >= 75) & 
                              (df['Previous_Admissions'] >= 2)).astype(int)
    df['Hemodynamic_Instability'] = ((df['Systolic_BP'] <= 100) | 
                                    (df['Heart_Rate'] >= 100)).astype(int)
    
    # 5. Polynomial features
    df['NT_proBNP_log'] = np.log(df['NT_proBNP'].clip(lower=100))
    df['NT_proBNP_log_squared'] = df['NT_proBNP_log'] ** 2
    df['Age_squared'] = (df['Age'] / 10) ** 2
    df['Creatinine_squared'] = df['Creatinine'] ** 2
    
    # 6. Binned features
    df['Age_Group'] = pd.cut(df['Age'], bins=[0, 65, 75, 85, 100], 
                            labels=[0, 1, 2, 3]).astype(int)
    df['EF_Category'] = pd.cut(df['Ejection_Fraction'], 
                              bins=[0, 35, 50, 100], 
                              labels=[0, 1, 2]).astype(int)
    df['NT_proBNP_Category'] = pd.cut(df['NT_proBNP'], 
                                     bins=[0, 1000, 3000, 10000], 
                                     labels=[0, 1, 2]).astype(int)
    
    return df

def predict_readmission(model_package, patient_data):
    """Make prediction using the improved model"""
    model = model_package['model']
    scaler = model_package['scaler']
    feature_names = model_package['feature_names']
    needs_scaling = model_package['needs_scaling']
    
    # Apply feature engineering
    df_engineered = advanced_feature_engineering(patient_data)
    
    # Select only the features used in training
    df_features = df_engineered[feature_names]
    
    # Apply scaling if needed
    if needs_scaling:
        df_scaled = scaler.transform(df_features)
        prediction_proba = model.predict_proba(df_scaled)[0]
    else:
        prediction_proba = model.predict_proba(df_features)[0]
    
    return prediction_proba[1]  # Return probability of readmission

def get_risk_level(probability):
    """Categorize risk level based on probability"""
    if probability >= 0.65:
        return "High Risk", "🔴", "#ff4444"
    elif probability >= 0.35:
        return "Medium Risk", "🟡", "#ffaa00"
    else:
        return "Low Risk", "🟢", "#44ff44"

def main():
    st.title("❤️ Advanced Heart Failure Readmission Risk Predictor")
    st.markdown("### Enhanced ML Model with Advanced Feature Engineering")
    
    # Load model
    model_package = load_model()
    if model_package is None:
        return
    
    # Display model info
    st.sidebar.markdown("### 🤖 Model Information")
    st.sidebar.info(f"""
    **Model Type:** {model_package['model_name']}
    **AUC Score:** {model_package['performance']['auc']:.3f}
    **Features:** {len(model_package['feature_names'])} advanced features
    **Training:** SMOTE-balanced with {model_package['performance']['recall']:.1%} recall
    """)
    
    # Create two columns for input and results
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("Patient Information")
        
        # Demographics
        st.subheader("Demographics")
        age = st.slider("Age", 18, 100, 65)
        gender = st.selectbox("Gender", ["Male", "Female"])
        ethnicity = st.selectbox("Ethnicity", ["White", "Black", "Hispanic", "Asian", "Other"])
        
        # Clinical History
        st.subheader("Clinical History")
        previous_admissions = st.slider("Previous Admissions", 0, 10, 1)
        length_of_stay = st.slider("Length of Stay (days)", 1, 30, 5)
        discharge_disposition = st.selectbox(
            "Discharge Disposition", 
            ["Home", "Rehab", "Nursing Facility", "Expired", "AMA"]
        )
        
        # Vital Signs
        st.subheader("Vital Signs")
        pulse = st.slider("Pulse (bpm)", 40, 200, 80)
        temperature = st.slider("Temperature (°C)", 35.0, 42.0, 37.0, 0.1)
        heart_rate = st.slider("Heart Rate (bpm)", 40, 200, 80)
        systolic_bp = st.slider("Systolic BP (mmHg)", 80, 250, 120)
        diastolic_bp = st.slider("Diastolic BP (mmHg)", 40, 150, 80)
        respiratory_rate = st.slider("Respiratory Rate (breaths/min)", 10, 40, 18)
        
        # Laboratory Values
        st.subheader("Laboratory Values")
        bun = st.slider("BUN (mg/dL)", 5, 100, 20)
        creatinine = st.slider("Creatinine (mg/dL)", 0.5, 5.0, 1.2, 0.1)
        sodium = st.slider("Sodium (mEq/L)", 120, 160, 140)
        hemoglobin = st.slider("Hemoglobin (g/dL)", 6.0, 20.0, 12.0, 0.1)
        nt_probnp = st.slider("NT-proBNP (pg/mL)", 100, 10000, 2000)
        ejection_fraction = st.slider("Ejection Fraction (%)", 10, 80, 50)
    
    with col2:
        st.header("Advanced Risk Assessment")
        
        # Encode categorical variables
        encoders = model_package['encoders']
        gender_encoded = encoders['gender'].transform([gender])[0]
        ethnicity_encoded = encoders['ethnicity'].transform([ethnicity])[0]
        discharge_encoded = encoders['discharge'].transform([discharge_disposition])[0]
        
        # Prepare patient data
        patient_data = {
            'Age': age,
            'Gender_encoded': gender_encoded,
            'Ethnicity_encoded': ethnicity_encoded,
            'Length_of_Stay': length_of_stay,
            'Previous_Admissions': previous_admissions,
            'Discharge_Disposition_encoded': discharge_encoded,
            'Pulse': pulse,
            'Temperature': temperature,
            'Heart_Rate': heart_rate,
            'Systolic_BP': systolic_bp,
            'Diastolic_BP': diastolic_bp,
            'Respiratory_Rate': respiratory_rate,
            'BUN': bun,
            'Creatinine': creatinine,
            'Sodium': sodium,
            'Hemoglobin': hemoglobin,
            'NT_proBNP': nt_probnp,
            'Ejection_Fraction': ejection_fraction
        }
        
        # Make prediction
        probability = predict_readmission(model_package, patient_data)
        risk_level, emoji, color = get_risk_level(probability)
        
        # Display risk gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = probability * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "30-Day Readmission Risk (%)"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 35], 'color': "lightgreen"},
                    {'range': [35, 65], 'color': "yellow"},
                    {'range': [65, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 65
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk level display
        st.markdown(f"## {emoji} {risk_level}")
        st.markdown(f"**Probability: {probability:.1%}**")
        
        # Advanced risk scores
        st.subheader("Advanced Risk Scores")
        
        # Calculate some of the engineered features for display
        kidney_risk = (np.log(max(creatinine, 1.0)) * 3.78 + np.log(max(bun, 6.0)) * 2.5)
        hf_severity = ((100 - ejection_fraction) / 10 + np.log(max(nt_probnp, 100)) / 2 + age / 20)
        
        st.write(f"**Kidney Risk Score:** {kidney_risk:.1f}")
        st.write(f"**HF Severity Score:** {hf_severity:.1f}")
        st.write(f"**BP Ratio:** {systolic_bp/max(diastolic_bp, 40):.2f}")
        st.write(f"**BUN/Creatinine:** {bun/max(creatinine, 0.5):.1f}")
        
        # Patient summary
        st.subheader("Patient Summary")
        st.write(f"**Age:** {age} years")
        st.write(f"**Previous Admissions:** {previous_admissions}")
        st.write(f"**Length of Stay:** {length_of_stay} days")
        st.write(f"**Discharge to:** {discharge_disposition}")
        st.write(f"**Ejection Fraction:** {ejection_fraction}%")
        st.write(f"**NT-proBNP:** {nt_probnp:,} pg/mL")
    
    # Clinical recommendations
    st.header("Enhanced Clinical Recommendations")
    
    if probability >= 0.65:
        st.error("""
        **🚨 High Risk Patient - Immediate Intensive Intervention:**
        - **Urgent follow-up within 24-48 hours**
        - **Consider inpatient observation or extended stay**
        - **Mandatory home health services or transitional care**
        - **Daily medication reconciliation and adherence monitoring**
        - **Intensive patient/family education on warning signs**
        - **Cardiology consultation within 24 hours if not involved**
        - **Consider advanced heart failure therapies**
        """)
    elif probability >= 0.35:
        st.warning("""
        **⚠️ Medium Risk Patient - Enhanced Monitoring Protocol:**
        - **Follow-up within 3-5 days (not 7-10)**
        - **Phone call within 24 hours post-discharge**
        - **Home health assessment within 48 hours**
        - **Medication review and optimization**
        - **Assess and address social determinants**
        - **Provide comprehensive heart failure education**
        - **Consider remote monitoring if available**
        """)
    else:
        st.success("""
        **✅ Low Risk Patient - Standard Enhanced Care:**
        - **Follow-up within 7-14 days**
        - **Phone call within 72 hours post-discharge**
        - **Standard heart failure self-management education**
        - **Ensure medication adherence plan**
        - **Provide clear discharge instructions**
        """)
    
    # Advanced risk factors analysis
    st.header("Advanced Risk Factor Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔴 Risk Factors Present")
        risk_factors = []
        
        if age >= 75:
            risk_factors.append(f"Advanced age ({age} years)")
        if previous_admissions >= 3:
            risk_factors.append(f"Multiple previous admissions ({previous_admissions})")
        if ejection_fraction <= 35:
            risk_factors.append(f"Severely reduced EF ({ejection_fraction}%)")
        if nt_probnp >= 4000:
            risk_factors.append(f"Very elevated NT-proBNP ({nt_probnp:,})")
        if creatinine >= 2.0:
            risk_factors.append(f"Significant kidney dysfunction (Cr {creatinine})")
        if sodium <= 130:
            risk_factors.append(f"Severe hyponatremia (Na {sodium})")
        if systolic_bp <= 100:
            risk_factors.append(f"Hypotension (SBP {systolic_bp})")
        if length_of_stay >= 10:
            risk_factors.append(f"Extended stay ({length_of_stay} days)")
        if discharge_disposition in ["Nursing Facility", "Rehab"]:
            risk_factors.append(f"Discharge to {discharge_disposition.lower()}")
        
        # Advanced risk combinations
        if (ejection_fraction <= 35) and (nt_probnp >= 2000):
            risk_factors.append("Severe heart failure syndrome")
        if (age >= 75) and (previous_admissions >= 2):
            risk_factors.append("Elderly with recurrent admissions")
        if (creatinine >= 1.5) or (bun >= 30):
            risk_factors.append("Kidney dysfunction present")
        if (systolic_bp <= 100) or (heart_rate >= 100):
            risk_factors.append("Hemodynamic instability")
        
        if risk_factors:
            for factor in risk_factors:
                st.markdown(f"• {factor}")
        else:
            st.markdown("**No major risk factors identified**")
    
    with col2:
        st.subheader("🟢 Protective Factors")
        protective_factors = []
        
        if age < 65:
            protective_factors.append(f"Younger age ({age} years)")
        if previous_admissions == 0:
            protective_factors.append("No previous admissions")
        if ejection_fraction >= 50:
            protective_factors.append(f"Preserved EF ({ejection_fraction}%)")
        if nt_probnp <= 1500:
            protective_factors.append(f"Normal NT-proBNP ({nt_probnp:,})")
        if creatinine <= 1.2:
            protective_factors.append(f"Normal kidney function (Cr {creatinine})")
        if sodium >= 138:
            protective_factors.append(f"Normal sodium (Na {sodium})")
        if length_of_stay <= 3:
            protective_factors.append(f"Short stay ({length_of_stay} days)")
        if discharge_disposition == "Home":
            protective_factors.append("Discharge to home")
        
        if protective_factors:
            for factor in protective_factors:
                st.markdown(f"• {factor}")
        else:
            st.markdown("**Limited protective factors present**")
    
    # Model performance info
    st.header("Model Performance Information")
    st.info(f"""
    **Advanced Model Performance:**
    - AUC: {model_package['performance']['auc']:.3f} (5.8% improvement over baseline)
    - Sensitivity: {model_package['performance']['recall']:.1%} (ability to identify readmissions)
    - Precision: {model_package['performance']['precision']:.1%} (accuracy of readmission predictions)
    - Uses 38 engineered features including clinical risk scores and interactions
    - Trained with SMOTE balancing to handle class imbalance
    
    **Note:** This model shows modest improvement and is designed for research/demonstration purposes. 
    Clinical decisions should always involve qualified healthcare professionals.
    """)

if __name__ == "__main__":
    main()