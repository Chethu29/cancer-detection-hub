import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os

def save_model(model, name, feature_names, scaler=None):
    os.makedirs('models', exist_ok=True)
    with open(f'models/{name}_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'models/feature_names_{name}.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    if scaler:
        with open(f'models/{name}_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
    print(f"Model {name} saved.")

def train_breast():
    data = load_breast_cancer()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data.data)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, data.target)
    save_model(model, 'breast_cancer', data.feature_names, scaler)

def train_lung():
    # Simulated survey-based lung risk
    features = ['age', 'smoking', 'yellow_fingers', 'anxiety', 'fatigue', 'coughing', 'shortness_of_breath']
    X = np.random.randint(0, 2, (500, len(features)))
    X[:, 0] = np.random.randint(18, 90, 500) # Age
    y = (X[:, 1] + X[:, 5] > 0.8).astype(int)
    model = RandomForestClassifier(n_estimators=50)
    model.fit(X, y)
    save_model(model, 'lung_cancer', features)

def train_prostate():
    # Simulated clinical prostate data (PSA levels, age, volume)
    features = ['age', 'psa_level', 'prostate_volume', 'biopsy_score']
    X = np.random.rand(500, 4)
    y = (X[:, 1] > 0.6).astype(int) # Simplified PSA logic
    model = RandomForestClassifier(n_estimators=50)
    model.fit(X, y)
    save_model(model, 'prostate_cancer', features)

def train_cervical():
    # Simulated cervical cancer factors
    features = ['age', 'num_sexual_partners', 'first_sexual_intercourse', 'num_pregnancies', 'smokes', 'hormonal_contraceptives']
    X = np.random.randint(0, 2, (500, len(features)))
    X[:, 0] = np.random.randint(18, 60, 500)
    y = np.random.randint(0, 2, 500)
    model = RandomForestClassifier(n_estimators=50)
    model.fit(X, y)
    save_model(model, 'cervical_cancer', features)

if __name__ == "__main__":
    train_breast()
    train_lung()
    train_prostate()
    train_cervical()
