import streamlit as st
import numpy as np

def load_css():
    st.markdown("""
        <style>
        .main {
            background-color: #f5f7f9;
        }
        .stButton>button {
            width: 100%;
            border-radius: 5px;
            height: 3em;
            background-color: #ff4b4b;
            color: white;
        }
        .result-box {
            padding: 20px;
            border-radius: 10px;
            background-color: white;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        </style>
    """, unsafe_allow_html=True)

def preprocess_image(image, target_size=(128, 128)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def get_prediction_label(pred_idx, mode='ml'):
    if mode == 'ml':
        return "Malignant" if pred_idx == 0 else "Benign"
    else:
        # Assuming 0: Benign, 1: Malignant for DL demo
        return "Benign" if pred_idx == 0 else "Malignant"
