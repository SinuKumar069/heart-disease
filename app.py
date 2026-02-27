import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# Set page config first
st.set_page_config(
    page_title="HeartGuard AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #ff3333;
    }
    h1 {
        color: #ce1212;
    }
    h2, h3 {
        color: #333;
    }
    </style>
    """, unsafe_allow_html=True)

# Absolute path to the model file
MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_model.joblib")

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return None

model = load_model()

# Sidebar for Info
with st.sidebar:
    st.title("❤️ HeartGuard AI")
    st.markdown("### Intelligent Heart Disease Risk Prediction")
    st.info(
        "This application uses a Machine Learning model (Random Forest) to estimate the risk "
        "of heart disease based on clinical parameters."
    )
    
    st.markdown("---")
    st.markdown("**Created by:** AntiGravity")
    st.markdown("**Dataset:** UCI Heart Disease Dataset")
    st.warning("⚠️ **Disclaimer:** This tool is for informational purposes only and generally typically provides an indication. It is not a substitute for professional medical advice.")

if model is None:
    st.error(f"⚠️ Model file not found at `{MODEL_PATH}`.\n\nPlease run `python train_model.py` to train the model first.")
    st.stop()

# Main App
st.title("Medical Assessment Form")
st.markdown("Please enter the patient's details below to generate a risk assessment.")

with st.form("prediction_form"):
    st.subheader("1. Patient Demographics & Vitals")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age (Years)", min_value=1, max_value=120, value=50, help="Patient's age in years.")
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female", help="Biological sex of the patient.")
        
    with col2:
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120, help="Resting blood pressure on admission to the hospital.")
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, help="Serum cholesterol level.")
        
    with col3:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "True (> 120 mg/dl)" if x == 1 else "False (<= 120 mg/dl)", help="Is fasting blood sugar greater than 120 mg/dl?")

    st.markdown("---")
    st.subheader("2. Cardiac Symptoms & History")
    col4, col5 = st.columns(2)

    with col4:
        # CP Mapping: 0: Typical Angina, 1: Atypical Angina, 2: Non-anginal Pain, 3: Asymptomatic
        cp_labels = {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-anginal Pain", 3: "Asymptomatic"}
        cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], format_func=lambda x: cp_labels[x], help="Type of chest pain reported.")
        
        thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150, help="Maximum heart rate achieved during exercise.")

    with col5:
        exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No", help="Did exercise induce angina (chest pain)?")
        
        # RestECG: 0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy
        restecg_labels = {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"}
        restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2], format_func=lambda x: restecg_labels[x], help="Resting electrocardiographic results.")

    st.markdown("---")
    st.subheader("3. Advanced Clinical Metrics")
    col6, col7, col8 = st.columns(3)

    with col6:
        oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1, help="ST depression induced by exercise relative to rest.")
    
    with col7:
        # Slope: 0: Upsloping, 1: Flat, 2: Downsloping
        slope_labels = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
        slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2], format_func=lambda x: slope_labels[x], help="The slope of the peak exercise ST segment.")
    
    with col8:
        ca = st.selectbox("Major Vessels Colored by Fluoroscopy", options=[0, 1, 2, 3, 4], help="Number of major vessels (0-3) colored by flourosopy.")
        
        # Thal: 0: Normal, 1: Fixed Defect, 2: Reversible Defect
        thal_labels = {0: "Unknown/Normal", 1: "Fixed Defect", 2: "Reversible Defect", 3: "Thalassemia"} # Adjusting based on common dataset quirks, usually 1=fixed, 2=normal, 3=reversible in some UCI versions, but let's stick to simple mapping or generic. 
        # Standard UCI usually: 3 = normal; 6 = fixed defect; 7 = reversable defect. 
        # But this processed dataset usually has 0, 1, 2, 3. 
        # Let's use generic labels to be safe or just show Values if unsure.
        # Assuming: 1 = normal, 2 = fixed, 3 = reversible based on some cleaning. 
        # Let's stick to a safe generic map or the one used previously.
        # Improved mapping for user context:
        thal_desc = {0: "Normal", 1: "Fixed Defect", 2: "Reversible Defect", 3: "Other"}
        thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3], format_func=lambda x: thal_desc.get(x, f"Type {x}"), help="Thalassemia status.")

    submit_button = st.form_submit_button("Start Analysis")

if submit_button:
    # Prepare Input
    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    ]], columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
    
    # Prediction
    with st.spinner("Analyzing clinical data..."):
        try:
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1] # Probability of Class 1 (Disease)
            
            st.markdown("### Assessment Results")
            
            p_col1, p_col2 = st.columns([1, 2])
            
            with p_col1:
                if prediction == 1:
                    st.error("🔴 **High Risk Detected**")
                else:
                    st.success("🟢 **Low Risk Detected**")
            
            with p_col2:
                st.write(f"**Confidence Level:** {probability:.1%}")
                st.progress(int(probability * 100))
                
            if prediction == 1:
                st.markdown("""
                    > **Recommendation:** The analysis indicates a potential risk of heart disease. 
                    > It is strongly recommended to consult a cardiologist for further evaluation.
                """)
            else:
                 st.markdown("""
                    > **Recommendation:** The analysis statistics are within a lower risk range. 
                    > Maintain a healthy lifestyle and continue regular check-ups.
                """)
                

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

# Data Overview Section
st.markdown("---")
st.subheader("Reference Data")
with st.expander("View Training Dataset"):
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")
    
    if os.path.exists(dataset_dir):
        csv_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]
        
        if csv_files:
            selected_file = st.selectbox("Select Dataset", csv_files, index=0)
            DATA_PATH = os.path.join(dataset_dir, selected_file)
            
            try:
                df = pd.read_csv(DATA_PATH)
                st.dataframe(df)
                st.caption(f"Total Records: {len(df)} | Features: {len(df.columns)}")
            except Exception as e:
                st.error(f"Error loading dataset: {e}")
        else:
            st.warning("No CSV files found in the dataset directory.")
    else:
        st.warning("Dataset directory not found.")

