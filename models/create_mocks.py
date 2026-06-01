import pickle
import numpy as np
import os

def create_mocks():
    os.makedirs('models', exist_ok=True)
    
    # Mock Feature Names
    feature_names = [
        'mean radius', 'mean texture', 'mean perimeter', 'mean area',
        'mean smoothness', 'mean compactness', 'mean concavity',
        'mean concave points', 'mean symmetry', 'mean fractal dimension'
    ]
    with open('models/feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    
    print("Mock feature names created.")

if __name__ == "__main__":
    create_mocks()
