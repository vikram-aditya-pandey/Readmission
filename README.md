# Heart Failure Readmission Risk Predictor

A machine learning-powered web application to predict 30-day readmission risk for heart failure patients, designed for healthcare professionals to make informed discharge decisions.

## 🎯 Problem Statement

Heart failure readmissions within 30 days are a critical healthcare challenge, affecting patient outcomes and hospital costs. This tool helps clinicians identify high-risk patients who need enhanced post-discharge care.

## 🚀 Features

- **Real-time Risk Assessment**: Instant 30-day readmission probability calculation
- **Interactive Dashboard**: User-friendly interface for healthcare professionals
- **Clinical Recommendations**: Actionable guidance based on risk level
- **Risk Factor Analysis**: Detailed breakdown of contributing factors
- **Visual Risk Display**: Intuitive gauge chart for quick assessment

## 📊 Model Performance

- **Algorithm**: Random Forest Classifier with balanced class weights
- **AUC Score**: 0.485 (baseline performance on provided dataset)
- **Key Features**: Age, NT-proBNP, Creatinine, Systolic BP, Ejection Fraction

## 🛠️ Technology Stack

- **Backend**: Python, scikit-learn, pandas
- **Frontend**: Streamlit
- **Visualization**: Plotly
- **Deployment**: Local/Cloud ready

## 📋 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd heart-failure-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model**
   ```bash
   python simple_model.py
   ```

4. **Run the application**
   ```bash
   streamlit run simple_app.py
   ```

5. **Access the app**
   - Open your browser to `http://localhost:8501`

## 📈 Usage

### For Healthcare Professionals:

1. **Enter Patient Data**: Input demographics, clinical history, and lab values
2. **View Risk Assessment**: See probability and risk level (Low/Medium/High)
3. **Review Recommendations**: Get specific clinical guidance based on risk
4. **Analyze Risk Factors**: Understand what drives the patient's risk

### Sample Test Cases:

**High-Risk Patient:**
- Age: 85, Previous Admissions: 5, EF: 25%, NT-proBNP: 8500
- Expected: High risk with intensive follow-up recommendations

**Low-Risk Patient:**
- Age: 55, Previous Admissions: 0, EF: 55%, NT-proBNP: 1200
- Expected: Low risk with standard care recommendations

## 🏥 Clinical Impact

### Risk Stratification:
- **High Risk (≥60%)**: Intensive intervention, 3-5 day follow-up
- **Medium Risk (35-59%)**: Enhanced monitoring, 7-10 day follow-up  
- **Low Risk (<35%)**: Standard care, 2-week follow-up

### Key Risk Factors Identified:
1. Advanced age (>75 years)
2. Multiple previous admissions (≥3)
3. Reduced ejection fraction (<35%)
4. Elevated NT-proBNP (>4000 pg/mL)
5. Kidney dysfunction (Creatinine >2.0)
6. Hyponatremia (Sodium <130)

## 📁 Project Structure

```
heart-failure-predictor/
├── simple_app.py              # Main Streamlit application
├── simple_model.py            # Model training script
├── train_model.py             # Advanced model training (alternative)
├── demo.py                    # Model testing script
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── GHW_HeartFailure_Readmission.csv  # Training dataset
└── simple_heart_failure_model.pkl    # Trained model
```

## 🔬 Model Details

### Features Used:
- **Demographics**: Age
- **Clinical History**: Previous admissions, length of stay, discharge disposition
- **Vital Signs**: Systolic blood pressure
- **Laboratory Values**: NT-proBNP, ejection fraction, creatinine, sodium, BUN

### Model Architecture:
- Random Forest with 100 trees
- Balanced class weights to handle imbalanced data
- Cross-validation for robust performance estimation

## 🎯 Future Enhancements

1. **Model Improvements**:
   - Ensemble methods combining multiple algorithms
   - Feature engineering for better predictive power
   - Integration with real-time EHR data

2. **Clinical Integration**:
   - FHIR API compatibility
   - Integration with hospital systems
   - Mobile app for point-of-care use

3. **Advanced Analytics**:
   - Survival analysis for time-to-readmission
   - Subgroup analysis by demographics
   - Cost-effectiveness modeling

## 📊 Validation & Testing

Run the demo script to test model predictions:
```bash
python demo.py
```

This will show predictions for sample high-risk and low-risk patients.

## 🤝 Contributing

This project was developed for the Global Health Hackathon. Contributions welcome for:
- Model performance improvements
- UI/UX enhancements
- Clinical workflow integration
- Additional validation studies

## 📄 License

MIT License - See LICENSE file for details

## 👥 Team

Developed for the Global Health Hackathon - Heart Failure Readmission Challenge

---

**Disclaimer**: This tool is for educational and research purposes. Clinical decisions should always involve qualified healthcare professionals and consider the complete clinical picture.