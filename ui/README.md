# Heart Disease Prediction UI

This folder contains the Streamlit web application for the Heart Disease Prediction System.

## 🚀 How to Run

1. **Install Dependencies**
   ```bash
   pip install -r ../requirements.txt
   ```

2. **Run the Application**
   ```bash
   streamlit run app.py
   ```

3. **Access the Application**
   - The app will automatically open in your default web browser
   - Default URL: http://localhost:8501

## 📋 Features

- **Interactive Prediction Form**: Input patient data through an intuitive web interface
- **Real-time Predictions**: Get instant heart disease predictions with confidence scores
- **Model Performance Metrics**: View detailed model performance statistics
- **Feature Importance**: Visualize which features contribute most to predictions
- **Responsive Design**: Works on desktop and mobile devices

## 🔧 Requirements

- Python 3.8+
- Trained model files in `../models/` directory:
  - `final_model.pkl` (Random Forest model)
  - `scaler.pkl` (StandardScaler)

## ⚠️ Important Notes

- This application is for educational purposes only
- Not intended for medical diagnosis or treatment decisions
- Always consult healthcare professionals for medical advice
