import os
import pickle
import numpy as np

def test_ml_models():
    model_map = {
        "Breast": "breast_cancer",
        "Lung": "lung_cancer",
        "Prostate": "prostate_cancer",
        "Cervical": "cervical_cancer"
    }
    
    for cancer_type, m_name in model_map.items():
        print(f"Testing {m_name}...")
        try:
            with open(f'models/{m_name}_model.pkl', 'rb') as f: model = pickle.load(f)
            with open(f'models/feature_names_{m_name}.pkl', 'rb') as f: features = pickle.load(f)
            
            input_data = [0.0] * len(features)
            
            if m_name == "breast_cancer" and os.path.exists('models/breast_cancer_scaler.pkl'):
                 with open('models/breast_cancer_scaler.pkl', 'rb') as f: scaler = pickle.load(f)
                 input_data = scaler.transform([input_data])[0]
            
            pred = model.predict([input_data])[0]
            print(f"  Success: {pred}")
        except Exception as e:
            print(f"  Error: {e}")

test_ml_models()
