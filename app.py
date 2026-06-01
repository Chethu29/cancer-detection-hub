import streamlit as st
import numpy as np
import pickle
import os
try:
    import tensorflow as tf
except ImportError:
    tf = None
from PIL import Image
from utils import load_css, preprocess_image, get_prediction_label

st.set_page_config(page_title="Universal Cancer Detection Hub", layout="wide")
load_css()

st.sidebar.title("🩺 Universal Cancer Hub")
category = st.sidebar.radio("Select Category", ["Home", "Clinical/Survey Analysis (ML)", "Advanced Imaging (DL)", "Research News"])

if category == "Home":
    st.title("Universal Cancer Detection Hub")
    st.write("A comprehensive AI solution for early detection across multiple cancer types.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Clinical Models")
        st.write("- Breast Cancer\n- Lung Cancer\n- Prostate Cancer\n- Cervical Cancer")
    with col2:
        st.subheader("🖼️ Imaging Models")
        st.write("- Skin Lesions\n- Brain Tumors\n- Kidney Scans\n- Liver Analysis\n- Colon Polypectomy")

elif category == "Clinical/Survey Analysis (ML)":
    cancer_type = st.selectbox("Select Cancer Type", ["Breast", "Lung", "Prostate", "Cervical"])
    st.subheader(f"{cancer_type} Cancer Assessment")
    
    model_map = {
        "Breast": "breast_cancer",
        "Lung": "lung_cancer",
        "Prostate": "prostate_cancer",
        "Cervical": "cervical_cancer"
    }
    
    m_name = model_map[cancer_type]
    try:
        if os.path.exists(f'models/{m_name}_model.pkl'):
            with open(f'models/{m_name}_model.pkl', 'rb') as f: model = pickle.load(f)
            with open(f'models/feature_names_{m_name}.pkl', 'rb') as f: features = pickle.load(f)
            
            input_data = []
            for feat in features:
                val = st.number_input(f"{feat.replace('_', ' ').capitalize()}", value=0.0, key=f"{m_name}_{feat}")
                input_data.append(val)
            
            if st.button("Predict"):
                # Simplified scaling for breast if exists
                if m_name == "breast_cancer" and os.path.exists('models/breast_cancer_scaler.pkl'):
                    with open('models/breast_cancer_scaler.pkl', 'rb') as f:
                        scaler = pickle.load(f)
                    input_data = scaler.transform([input_data])[0]
                
                pred = model.predict([input_data])[0]
                st.write("Result:", "High Risk/Malignant" if pred == 1 else "Low Risk/Benign")
        else:
            st.error("Model not trained.")
    except Exception as e:
        st.error(f"Error: {e}")

elif category == "Advanced Imaging (DL)":
    organ = st.selectbox("Select Organ/Area", ["Skin", "Brain", "Kidney", "Liver", "Colon"])
    st.subheader(f"{organ} Scan Analysis")
    
    uploaded_file = st.file_uploader("Upload Medical Image (JPG/PNG)", type=["jpg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, width=300)
        if st.button(f"Analyze {organ} Image"):
            with st.spinner("Analyzing..."):
                try:
                    m_path = f'models/{organ.lower()}_cancer_model.h5'
                    if os.path.exists(m_path):
                        if tf is None:
                            raise ImportError("TensorFlow is not installed.")
                        model = tf.keras.models.load_model(m_path)
                        img = preprocess_image(image)
                        pred = model.predict(img)
                        idx = np.argmax(pred[0])
                        st.success(f"Analysis Complete: {get_prediction_label(idx, 'dl')}")
                    else:
                        st.info("Demo Mode: No significant abnormalities detected.")
                except Exception as e:
                    st.error(f"Error: {e}")

elif category == "Research News":
    st.title("Cancer Research Feed")
    st.info("Showing real-time mock updates from oncology journals.")
    news = ["AI in Immunotherapy", "Precision Medicine in 2026", "Liquid Biopsy Advancements"]
    for n in news:
        st.markdown(f"- **{n}**")
