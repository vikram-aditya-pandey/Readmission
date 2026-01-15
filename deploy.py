"""
Deployment script for Heart Failure Readmission Predictor
Handles model training, validation, and app startup
"""

import os
import subprocess
import sys
import time

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'pandas', 'scikit-learn', 'streamlit', 'plotly', 'joblib', 'numpy'
    ]
    
    print("🔍 Checking dependencies...")
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package}")
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
        print("✅ All packages installed!")
    else:
        print("✅ All dependencies satisfied!")
    
    return True

def check_data():
    """Check if required data files exist"""
    required_files = ['GHW_HeartFailure_Readmission.csv']
    
    print("\n📁 Checking data files...")
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - Missing!")
            return False
    
    return True

def train_model():
    """Train the machine learning model"""
    print("\n🤖 Training machine learning model...")
    
    if os.path.exists('simple_heart_failure_model.pkl'):
        print("✅ Model already exists. Skipping training.")
        return True
    
    try:
        result = subprocess.run([sys.executable, 'simple_model.py'], 
                              capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ Model training completed successfully!")
            return True
        else:
            print(f"❌ Model training failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Model training timed out")
        return False
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False

def validate_model():
    """Validate the trained model"""
    print("\n🧪 Validating model...")
    
    try:
        result = subprocess.run([sys.executable, 'demo.py'], 
                              capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✅ Model validation passed!")
            print("Sample predictions:")
            print(result.stdout)
            return True
        else:
            print(f"❌ Model validation failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error during validation: {e}")
        return False

def start_app():
    """Start the Streamlit application"""
    print("\n🚀 Starting Heart Failure Readmission Predictor...")
    print("📱 The app will open in your default browser")
    print("🌐 Local URL: http://localhost:8501")
    print("\n⏹️  Press Ctrl+C to stop the application")
    
    try:
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'simple_app.py'])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")

def main():
    """Main deployment function"""
    print("🏥 HEART FAILURE READMISSION PREDICTOR")
    print("=" * 50)
    print("Global Health Hackathon Deployment Script")
    print("=" * 50)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("❌ Dependency check failed. Exiting.")
        return
    
    # Step 2: Check data files
    if not check_data():
        print("❌ Data file check failed. Please ensure GHW_HeartFailure_Readmission.csv is present.")
        return
    
    # Step 3: Train model
    if not train_model():
        print("❌ Model training failed. Exiting.")
        return
    
    # Step 4: Validate model
    if not validate_model():
        print("⚠️  Model validation had issues, but continuing...")
    
    # Step 5: Start application
    print("\n🎉 Deployment successful! Starting application...")
    time.sleep(2)
    start_app()

if __name__ == "__main__":
    main()