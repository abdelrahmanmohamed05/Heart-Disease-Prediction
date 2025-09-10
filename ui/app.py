import streamlit as st
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🫀 Advanced Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.3);
        font-family: 'Inter', sans-serif;
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: none;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(255, 107, 107, 0.2);
        color: white;
        font-family: 'Inter', sans-serif;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(255, 107, 107, 0.3);
    }
    
    .categorical-card {
        background: linear-gradient(135deg, #4834d4 0%, #686de0 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: none;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(72, 52, 212, 0.2);
        color: white;
        font-family: 'Inter', sans-serif;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .categorical-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(72, 52, 212, 0.3);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin: 2rem 0;
        box-shadow: 0 20px 40px rgba(0, 184, 148, 0.3);
        font-family: 'Inter', sans-serif;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #fdcb6e 0%, #e17055 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(253, 203, 110, 0.2);
        font-family: 'Inter', sans-serif;
    }
    
    .metric-card .stMetric {
        color: white !important;
    }
    
    .metric-card .stMetric > div > div {
        color: white !important;
        font-weight: 600 !important;
        font-size: 1.2rem !important;
    }
    
    .metric-card .stMetric > div > div[data-testid="metric-value"] {
        color: white !important;
        font-weight: 700 !important;
        font-size: 1.5rem !important;
    }
    
    .metric-card .stMetric > div > div[data-testid="metric-delta"] {
        color: rgba(255, 255, 255, 0.8) !important;
    }
    
    /* Additional styling for metric values */
    div[data-testid="metric-container"] {
        background: transparent !important;
    }
    
    div[data-testid="metric-container"] > div {
        color: white !important;
    }
    
    div[data-testid="metric-container"] > div > div {
        color: white !important;
        font-weight: 600 !important;
    }
    
    /* Ensure metric values are visible */
    .stMetric {
        color: white !important;
    }
    
    .stMetric * {
        color: white !important;
    }
    
    .sidebar-card {
        background: linear-gradient(135deg, #6c5ce7 0%, #a29bfe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(108, 92, 231, 0.2);
        font-family: 'Inter', sans-serif;
    }
    
    .stSelectbox > div > div {
        background-color: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        border: 2px solid rgba(255, 255, 255, 0.3);
    }
    
    .stNumberInput > div > div > input {
        background-color: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        border: 2px solid rgba(255, 255, 255, 0.3);
        color: #2d3436;
        font-weight: 500;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #fd79a8 0%, #fdcb6e 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        box-shadow: 0 10px 25px rgba(253, 121, 168, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 15px 35px rgba(253, 121, 168, 0.4);
    }
    
    .success-message {
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: 600;
        margin: 1rem 0;
    }
    
    .error-message {
        background: linear-gradient(135deg, #e17055 0%, #d63031 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: 600;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_prepare_data():
    """Load and prepare the heart disease dataset"""
    try:
        # Load the data - fix the path
        current_dir = Path(__file__).parent  # This is the ui folder
        project_root = current_dir.parent    # This is the Heart_Diseases_Project folder
        data_path = project_root / "Data" / "heart_disease_cleaned_ohe.csv"
        
        # Debug: show the path being used
        st.write(f"Current directory: {current_dir}")
        st.write(f"Project root: {project_root}")
        st.write(f"Looking for data at: {data_path}")
        st.write(f"File exists: {data_path.exists()}")
        
        # Try alternative paths
        alt_path1 = Path("../Data/heart_disease_cleaned_ohe.csv")
        alt_path2 = Path("Data/heart_disease_cleaned_ohe.csv")
        
        st.write(f"Alternative path 1: {alt_path1}")
        st.write(f"Alternative path 1 exists: {alt_path1.exists()}")
        st.write(f"Alternative path 2: {alt_path2}")
        st.write(f"Alternative path 2 exists: {alt_path2.exists()}")
        
        # Try to load the data with multiple fallbacks
        if data_path.exists():
            df = pd.read_csv(data_path)
            st.success(f"✅ Loaded data from: {data_path}")
        elif alt_path1.exists():
            df = pd.read_csv(alt_path1)
            st.success(f"✅ Loaded data from: {alt_path1}")
        elif alt_path2.exists():
            df = pd.read_csv(alt_path2)
            st.success(f"✅ Loaded data from: {alt_path2}")
        else:
            raise FileNotFoundError(f"Data file not found at any of these paths:\n- {data_path}\n- {alt_path1}\n- {alt_path2}")
        
        # Separate features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        return X, y, df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None

@st.cache_resource
def train_svm_model(X, y):
    """Train SVM model with the data"""
    try:
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train SVM model
        svm_model = SVC(probability=True, random_state=42, C=1.0, kernel='rbf')
        svm_model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = svm_model.predict(X_test_scaled)
        y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        return svm_model, scaler, accuracy, auc_score, X_test, y_test, y_pred
    except Exception as e:
        st.error(f"Error training model: {str(e)}")
        return None, None, None, None, None, None

def create_input_form():
    """Create the advanced input form"""
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.markdown("### 🔢 Numerical Features")
    st.markdown("</div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        age = st.number_input("👤 Age (years)", min_value=1, max_value=120, value=50, 
                             help="Patient's age in years")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        trestbps = st.number_input("🩸 Resting Blood Pressure (mm Hg)", min_value=80, max_value=250, value=120,
                                  help="Resting blood pressure")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        chol = st.number_input("🧪 Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200,
                              help="Serum cholesterol in mg/dl")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        thalach = st.number_input("💓 Maximum Heart Rate", min_value=60, max_value=220, value=150,
                                 help="Maximum heart rate during exercise")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        oldpeak = st.number_input("📈 ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1,
                                 help="ST depression induced by exercise")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        ca = st.number_input("🫀 Major Vessels", min_value=0, max_value=4, value=0,
                            help="Number of major vessels colored by fluoroscopy")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        cp_options = {
            "Typical Angina": 0,
            "Atypical Angina": 1,
            "Non-anginal Pain": 2,
            "Asymptomatic": 3
        }
        cp = st.selectbox("💔 Chest Pain Type", options=list(cp_options.keys()))
        cp_value = cp_options[cp]
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
    st.markdown("### 🏷️ Categorical Features")
    st.markdown('</div>', unsafe_allow_html=True)
    
    col4, col5, col6 = st.columns(3)
    
    with col4:
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        restecg = st.selectbox("📊 Resting ECG", ["lv hypertrophy", "normal", "st-t abnormality"],
                              help="Resting electrocardiographic results")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        slope = st.selectbox("📈 ST Slope", ["downsloping", "flat", "upsloping"],
                            help="Slope of the peak exercise ST segment")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col5:
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        sex = st.selectbox("👥 Sex", ["Male", "Female"], help="Patient's sex")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        fbs = st.selectbox("🍯 Fasting Blood Sugar > 120", [True, False],
                          help="Fasting blood sugar > 120 mg/dl")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col6:
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        exang = st.selectbox("🏃 Exercise Induced Angina", [True, False],
                            help="Exercise induced angina")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="categorical-card">', unsafe_allow_html=True)
        thal = st.selectbox("🩸 Thalassemia", ["fixed defect", "normal", "reversable defect"],
                           help="Thalassemia type")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Create one-hot encoded features
    restecg_features = {
        'restecg_lv hypertrophy': restecg == "lv hypertrophy",
        'restecg_normal': restecg == "normal",
        'restecg_st-t abnormality': restecg == "st-t abnormality"
    }
    
    slope_features = {
        'slope_downsloping': slope == "downsloping",
        'slope_flat': slope == "flat",
        'slope_upsloping': slope == "upsloping"
    }
    
    sex_features = {
        'sex_Female': sex == "Female",
        'sex_Male': sex == "Male"
    }
    
    fbs_features = {
        'fbs_False': fbs == False,
        'fbs_True': fbs == True
    }
    
    exang_features = {
        'exang_False': exang == False,
        'exang_True': exang == True
    }
    
    thal_features = {
        'thal_fixed defect': thal == "fixed defect",
        'thal_normal': thal == "normal",
        'thal_reversable defect': thal == "reversable defect"
    }
    
    return {
        'age': age,
        'trestbps': trestbps,
        'chol': chol,
        'thalach': thalach,
        'oldpeak': oldpeak,
        'ca': ca,
        'cp': cp_value,
        **restecg_features,
        **slope_features,
        **sex_features,
        **fbs_features,
        **exang_features,
        **thal_features
    }

def predict_heart_disease(model, scaler, input_data, feature_names):
    """Make prediction using the trained model"""
    try:
        # Create DataFrame with features in the correct order
        df_data = {}
        for feature in feature_names:
            if feature in input_data:
                df_data[feature] = [input_data[feature]]
            else:
                st.error(f"Missing required feature: {feature}")
                return None, None
        
        df = pd.DataFrame(df_data)
        scaled_features = scaler.transform(df)
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0]
        
        return prediction, probability
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None

def display_results(prediction, probability):
    """Display prediction results with advanced styling"""
    if prediction is not None:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        
        if prediction == 1:
            st.markdown("## 🚨 **HIGH RISK** - Heart Disease Detected")
            st.markdown("### ⚠️ Please consult a cardiologist immediately!")
        else:
            st.markdown("## ✅ **LOW RISK** - No Heart Disease")
            st.markdown("### 🎉 Great news! Continue maintaining a healthy lifestyle!")
        
        # Display probabilities
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"### 📊 **No Heart Disease:** {probability[0]*100:.1f}%")
        with col2:
            st.markdown(f"### 📊 **Heart Disease:** {probability[1]*100:.1f}%")
        
        st.markdown('</div>', unsafe_allow_html=True)

def display_model_metrics(accuracy, auc_score, X_test, y_test, y_pred):
    """Display model performance metrics"""
    st.markdown("## 📈 Model Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🎯 Accuracy", f"{accuracy:.3f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📈 AUC Score", f"{auc_score:.3f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📊 Test Samples", len(y_test))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🔬 Model Type", "SVM (RBF Kernel)")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm, 
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["No Disease", "Heart Disease"],
                    y=["No Disease", "Heart Disease"],
                    color_continuous_scale="Blues",
                    title="Confusion Matrix")
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application function"""
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🫀 Advanced Heart Disease Predictor</h1>
        <p>AI-Powered Medical Diagnosis with Real-time SVM Model Training</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data and train model
    with st.spinner("🔄 Loading data and training SVM model..."):
        X, y, df = load_and_prepare_data()
        
        if X is not None and y is not None:
            model, scaler, accuracy, auc_score, X_test, y_test, y_pred = train_svm_model(X, y)
            
            if model is not None:
                st.success("✅ Model trained successfully!")
                
                # Sidebar
                with st.sidebar:
                    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
                    st.markdown("### 🏥 About This App")
                    st.markdown("""
                    This advanced heart disease predictor uses:
                    - **SVM (Support Vector Machine)** with RBF kernel
                    - **22 medical features** for comprehensive analysis
                    - **Real-time model training** on your data
                    - **Advanced visualization** and styling
                    """)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
                    st.markdown("### 📊 Dataset Info")
                    st.metric("Total Samples", len(df))
                    st.metric("Features", len(X.columns))
                    st.metric("Model Accuracy", f"{accuracy:.3f}")
                    st.metric("AUC Score", f"{auc_score:.3f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Main content
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Input form
                    input_data = create_input_form()
                    
                    # Predict button
                    if st.button("🔮 Predict Heart Disease", type="primary"):
                        prediction, probability = predict_heart_disease(model, scaler, input_data, X.columns)
                        display_results(prediction, probability)
                
                with col2:
                    # Model metrics
                    display_model_metrics(accuracy, auc_score, X_test, y_test, y_pred)
                
                # Data preview
                st.markdown("## 📋 Dataset Preview")
                st.dataframe(df.head(10), use_container_width=True)
                
            else:
                st.error("❌ Failed to train the model. Please check your data.")
        else:
            st.error("❌ Failed to load the data. Please check the file path.")

if __name__ == "__main__":
    main()
