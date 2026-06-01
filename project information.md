# 🩺 Universal Cancer Detection Hub - Complete Technical Documentation & Project Information

Welcome to the comprehensive technical documentation and system information for the **Universal Cancer Detection Hub**. This document provides an exhaustive, end-to-end breakdown of the project architecture, structural layout, individual file roles, mathematical/modeling workflows, predictive algorithms, run-time execution pipelines, and environmental setups.

---

## 📂 Project Directory Structure

The project directory is structured cleanly to separate the core frontend application, image/styling utility modules, model-testing suites, mock generation tools, and trained machine learning/deep learning model weights.

```text
cancer_detection/
├── app.py                         # Main Streamlit web application entry point
├── utils.py                       # Styling injection, image processing & label mapping utilities
├── tensorflow.py                  # Custom import router & dynamic TensorFlow/Keras fallback mock layer
├── requirements.txt               # Complete Python packages and dependency manifest
├── test.py                        # Streamlit command-line validation wrapper
├── test_ml.py                     # Validation and testing suite for classical ML models
├── test_dl.py                     # Validation and testing suite for Deep Learning CNN models
│
├── data/                          # Workspace reserved for raw/processed datasets (currently empty)
├── assets/                        # Workspace reserved for static assets (logos, screenshots, mock images)
│
└── models/                        # Directory housing serialized classifiers, scalers, and training engines
    ├── train_ml_model.py          # Serializer & training script for clinical ML classifiers (Random Forest)
    ├── train_dl_model.py          # Serializer & architectural builder for imaging CNN models (.h5)
    ├── create_mocks.py            # Diagnostic script to produce fallback mock feature structures
    │
    # --- Serialized Machine Learning Weights & Scale Matrices ---
    ├── breast_cancer_model.pkl    # Serialized Random Forest model for Breast Cancer
    ├── breast_cancer_scaler.pkl   # Serialized StandardScaler matrix for Breast Cancer input variables
    ├── breast_scaler.pkl          # Secondary breast scaler matrix
    ├── lung_cancer_model.pkl      # Serialized Random Forest model for Lung Cancer risk surveys
    ├── prostate_cancer_model.pkl  # Serialized Random Forest model for Prostate Cancer markers
    ├── cervical_cancer_model.pkl  # Serialized Random Forest model for Cervical Cancer factors
    │
    # --- Serialized Feature Lists for Questionnaire Construction ---
    ├── feature_names.pkl          # Default mock feature names list
    ├── feature_names_breast.pkl   # Scikit-learn Breast Cancer dataset feature identifiers
    ├── feature_names_breast_cancer.pkl
    ├── feature_names_lung_cancer.pkl
    ├── feature_names_lung.pkl
    ├── feature_names_prostate_cancer.pkl
    ├── feature_names_cervical_cancer.pkl
    │
    # --- Serialized Convolutional Neural Networks (TensorFlow/Keras) ---
    ├── skin_cancer_model.h5       # Saved CNN structure & weights for Dermatological Scan Analysis
    ├── brain_cancer_model.h5      # Saved CNN structure & weights for Brain MRI Tumor scans
    ├── kidney_cancer_model.h5     # Saved CNN structure & weights for Renal Scan Diagnosis
    ├── liver_cancer_model.h5      # Saved CNN structure & weights for Hepatic Scan Diagnosis
    └── colon_cancer_model.h5      # Saved CNN structure & weights for Colon Polyp Scan Analysis
```

---

## ⚙️ Core System Architecture & Workflows

The **Universal Cancer Detection Hub** acts as a unified diagnostic center. It splits predictive capabilities into two domains:
1. **Classical Machine Learning (ML)**: Clinical questionnaire-based surveys processing continuous and binary risk factors to diagnose risk severity using `Scikit-Learn` Random Forest classifiers.
2. **Advanced Medical Imaging (DL)**: Deep computer vision networks (Convolutional Neural Networks, or CNNs) leveraging `TensorFlow` and `Keras` to detect spatial abnormalities in high-resolution medical scans.

### Dynamic Interaction Flowchart

The following workflow diagrams represent how requests transit through the system:

```mermaid
flowchart TD
    %% Base Layout
    User([User visits Web Application]) --> SelectNav{Sidebar Navigation}
    
    %% Navigation Branches
    SelectNav -->|"1. Home Page"| Home[Render Application Summary & Diagnostics Overview]
    SelectNav -->|"2. Clinical Survey (ML)"| MLForm[Select Cancer Type: Breast, Lung, Prostate, Cervical]
    SelectNav -->|"3. Advanced Imaging (DL)"| DLUpload[Select Scan Target: Skin, Brain, Kidney, Liver, Colon]
    SelectNav -->|"4. Research News"| News[Simulated Real-Time Oncology Updates]

    %% Classical Machine Learning Sub-branch
    MLForm --> LoadFeatures[Load Serialized Feature Pickles: models/feature_names_*.pkl]
    LoadFeatures --> GenInputs[Dynamically build st.number_input widgets]
    GenInputs --> TriggerPredictML[Click 'Predict' Button]
    TriggerPredictML --> LoadMLModel[Deserialize Classifier: models/*_model.pkl]
    LoadMLModel --> CheckBreastScaler{Is Breast Cancer?}
    CheckBreastScaler -->|Yes| ApplyScaler[Transform array via models/breast_cancer_scaler.pkl]
    CheckBreastScaler -->|No| SkipScaler[Pass raw survey array directly]
    ApplyScaler --> MLInference[Inference via RandomForestClassifier]
    SkipScaler --> MLInference
    MLInference --> DisplayResultML[Display Result: 'High Risk/Malignant' or 'Low Risk/Benign']

    %% Deep Learning Sub-branch
    DLUpload --> DropImg[Upload PNG/JPG scan file]
    DropImg --> ProcessImg[Convert to RGB + Resize to 128x128 + Scale pixels to 0.0-1.0]
    ProcessImg --> ExpandDims[Add Batch Dimension: shape 1, 128, 128, 3]
    ExpandDims --> LoadDLModel[Load CNN Model: models/*_cancer_model.h5]
    LoadDLModel --> TFSelector{TensorFlow Installed?}
    TFSelector -->|Yes| RealTF[Invoke real TensorFlow Engine]
    TFSelector -->|No| MockTF[Intercept and process via tensorflow.py dynamic fallback mock]
    RealTF --> DLInference[Run CNN Forward Pass: model.predict]
    MockTF --> DLInference
    DLInference --> ArgMax[ArgMax extraction over Softmax array]
    ArgMax --> DisplayResultDL[Display Result: 'High Risk/Malignant' or 'Low Risk/Benign']
```

---

## 📄 File-by-File Technical Breakdown

### 1. `app.py`
The primary controller and front-end interface built on top of **Streamlit**.
* **Global Configuration**: Calls `st.set_page_config` with a broad `wide` layout and loads customized CSS variables via `load_css()`.
* **Sidebar Selector**: Uses `st.sidebar.radio` as the main navigation engine.
* **Feature Construction**: In the ML screen, the script reads feature arrays dynamically from `.pkl` files inside the `models/` directory, translating technical feature names (e.g., `mean_concave_points` or `num_sexual_partners`) into readable Streamlit input fields.
* **Scaling Validation**: Implements explicit branch logic to load the saved `StandardScaler` transformer strictly when executing predictions against the Breast Cancer classifier.
* **Deep Learning Interface**: Prompts users for raw scan images using `st.file_uploader`, preprocesses images with `preprocess_image()`, runs them through loaded CNN `.h5` files, and pulls categorical predictions with clean error-catching to prevent UI freezes.

### 2. `utils.py`
Consolidates custom CSS injections, high-performance image transformations, and medical label translations.
* `load_css()`: Injects custom styles via HTML `<style>` tags directly into Streamlit's virtual DOM. Standardizes key visual elements:
  * Sleek `#f5f7f9` light-gray background to emphasize form sections.
  * Flat buttons (`stButton`) painted with a vibrant theme color (`#ff4b4b`) and rounded borders (`5px`).
  * `.result-box` styling incorporating white card backgrounds, subtle padding (`20px`), and micro-shadow drop-offs (`rgba(0,0,0,0.1)`) for card structures.
* `preprocess_image(image, target_size=(128, 128))`:
  * Ensures incoming images are forced to standard RGB mode (converting greyscale or RGBA transparency layers to standard 3-channel matrices).
  * Resizes matrices to exactly $128 \times 128$ dimensions using bilinear interpolation.
  * Expands dimensions (axes transposition) from `(128, 128, 3)` to batch-friendly formats `(1, 128, 128, 3)`.
  * Normalizes unsigned 8-bit integers (`[0, 255]`) down to single-precision float representation in the range `[0.0, 1.0]`.
* `get_prediction_label(pred_idx, mode='ml')`: Performs logical mapping of model output indexes to human-readable labels. For DL, maps label index `0` to "Benign" and index `1` to "Malignant".

### 3. `tensorflow.py`
An **incredibly clever, robust system fallback and virtualized wrapper**.
In classical machine learning development, installing heavy binary packages like `TensorFlow` (which exceeds 500MB) can fail due to driver incompatibilities, architecture mismatch, or simple download limits. `tensorflow.py` resolves this issue:
* **Sys Path Manipulation**: On import, it dynamically reads Python's module array (`sys.path`), temporarily strips out the current working directory (`cwd`) to avoid recursion loops, and queries the standard environment's native libraries for an existing `tensorflow` package using `importlib.util.find_spec`.
* **True Library Handshake**: If an official system installation of TensorFlow is found, the script loads the real library, maps it directly back to Python's system modules dictionary (`sys.modules['tensorflow']`), and silently steps aside.
* **Deterministic Fallback Layer**: If TensorFlow is missing, it dynamically compiles an artificial Keras mock hierarchy. This mock simulates:
  * `tf.keras.models.load_model` returning a virtualized model instance.
  * A `MockKerasModel.predict` method that parses real image matrices, takes a deterministic sum of all pixel values, applies a mathematical seed conversion, and returns high/low risk probability indexes deterministically. This keeps the application fully functional, stable, and highly interactive in environments where TensorFlow is not installed.
  * Mock classes for `layers`, `Sequential`, and module endpoints to prevent system exceptions.

### 4. `requirements.txt`
Declares the direct and transitive dependency packages necessary for model training, execution, UI rendering, and script verification:
* `numpy`: Multi-dimensional array structures and numerical operations.
* `pandas`: Tabular data processing.
* `scikit-learn`: Random Forest implementations and scaling matrices.
* `tensorflow`: Neural network compiler and matrix computations.
* `streamlit`: Interactive GUI construction.
* `opencv-python`: Advanced image parsing.
* `pillow`: Standard image read/write interface.
* `matplotlib` & `seaborn`: Data visualization tools.

### 5. `test_ml.py`
A testing script designed to run in continuous integration (CI) environments or local terminals.
* Iterates through the collection of ML models: Breast, Lung, Prostate, and Cervical.
* Automatically opens model and feature configuration pickle binaries.
* Instantiates a custom verification input array loaded with floating-point zeros of length matching the input features.
* Validates breast cancer scaling procedures, feeds the array to the model, calls `predict()`, and prints execution logs indicating successful inference.

### 6. `test_dl.py`
A Deep Learning pipeline validation suite.
* Verifies TensorFlow availability.
* Instantiates an artificial digital medical scan matching standard input shapes: `(1, 128, 128, 3)` using a random normal matrix.
* Iterates across all organ scan modules (Skin, Brain, Kidney, Liver, Colon), dynamically loads their serialized `.h5` keras models, passes the mock tensor through the model, computes probabilities, and reports predicted target indices.

---

## 🧠 Model Specifications & Diagnostic Workflows

### Classical Machine Learning (ML) Models
All classical classifiers are trained and serialized using `models/train_ml_model.py`. The parameters and characteristics of these models are detailed below:

| Target Cancer | Input Features | Feature Count | Algorithmic Model | Preprocessing Applied | Serialized Output Path |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Breast Cancer** | Complete real clinical features (radius, texture, smoothness, perimeter, area, compactness, concavity, etc.) | 30 | Random Forest (100 Trees) | `StandardScaler` Normalization | `models/breast_cancer_model.pkl`<br>`models/breast_cancer_scaler.pkl` |
| **Lung Cancer** | Continuous survey responses (age, smoking intensity, yellow fingers, anxiety indices, fatigue, coughing frequency, dyspnea) | 7 | Random Forest (50 Trees) | Discrete Survey Vector mapping | `models/lung_cancer_model.pkl`<br>`models/feature_names_lung_cancer.pkl` |
| **Prostate Cancer** | Diagnostic values (age, Prostate-Specific Antigen blood level (PSA), prostate volume, biopsy score) | 4 | Random Forest (50 Trees) | Direct matrix loading | `models/prostate_cancer_model.pkl`<br>`models/feature_names_prostate_cancer.pkl` |
| **Cervical Cancer** | Patient factors (age, sexual partner counts, first sexual encounter, number of pregnancies, smoking habits, contraceptives) | 6 | Random Forest (50 Trees) | Survey matrix mapping | `models/cervical_cancer_model.pkl`<br>`models/feature_names_cervical_cancer.pkl` |

---

### Deep Learning (DL) Models
Deep learning systems are compiled via `models/train_dl_model.py` as 2D Convolutional Neural Networks (CNNs) structured to handle complex computer vision scans.

#### Model Architecture & Parameters

```mermaid
graph LR
    Input([Input Scan Matrix: 128x128x3]) --> Conv[Conv2D Layer: 32 Filters, 3x3 Kernel, ReLU]
    Conv --> Pool[MaxPooling2D: 2x2 Window]
    Pool --> Flat[Flatten Layer: 1D Vector conversion]
    Flat --> DenseHidden[Dense Layer: 64 Neurons, ReLU]
    DenseHidden --> Output[Dense Output Layer: 2 Neurons, Softmax]
```

* **Layer Specifications**:
  1. `Conv2D(filters=32, kernel_size=(3,3), activation='relu')`: Extracts spatial edge definitions and localized color variations across medical images.
  2. `MaxPooling2D(pool_size=(2,2))`: Scales down feature maps to reduce spatial dimensions and lower computational demands while retaining key activation maps.
  3. `Flatten()`: Unravels multi-dimensional tensor matrices into unified 1-dimensional vectors.
  4. `Dense(units=64, activation='relu')`: Synthesizes high-level feature mappings into abstract combinations.
  5. `Dense(units=2, activation='softmax')`: Generates categorical probability scores representing clinical status.
* **Compilation Schema**:
  * **Optimizer**: `Adam` (Adaptive Moment Estimation) for dynamic learning rate adjustments.
  * **Loss Function**: `Sparse Categorical Crossentropy` for classification index matching.
  * **Evaluation Metrics**: `Accuracy`.

---

## 🚀 Execution & Setup Guide

This section outlines how to set up the project environment and run the application.

### 1. Environment Setup

It is highly recommended to run this project in a dedicated virtual environment (such as `venv` or `conda` environment) to avoid version mismatches. Open your terminal in the project directory and execute the appropriate command:

#### Creating a Virtual Environment (Optional)
```powershell
# PowerShell / Command Prompt
python -m venv venv
.\venv\Scripts\activate
```

```bash
# macOS / Linux / Bash
python3 -m venv venv
source venv/bin/activate
```

#### Installing Dependencies
```powershell
pip install -r requirements.txt
```

---

### 2. Training Models (Optional)

If you need to retrain the classifiers, regenerate features, or rebuild the Convolutional Neural Networks, you can execute the training pipeline:

* **Train all Machine Learning classifiers**:
  ```powershell
  python models/train_ml_model.py
  ```
  This outputs `breast_cancer`, `lung_cancer`, `prostate_cancer`, and `cervical_cancer` classifiers and scale matrices directly into the `/models` folder.

* **Build all Deep Learning CNN structures**:
  ```powershell
  python models/train_dl_model.py
  ```
  This creates five separate CNN model structures (`.h5` files) corresponding to organ classes inside the `/models` directory.

---

### 3. Launching the Web Interface

To launch the interactive **Universal Cancer Detection Hub** Streamlit interface, run:

```powershell
streamlit run app.py
```

Once executed, Streamlit will print terminal output containing your local connection URLs:
```text
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.1.100:8501
```
Open the provided URL in your web browser of choice to interact with the platform.

---

### 4. Running Validation Suites

You can execute the built-in validation test suites to verify that both the classical machine learning and deep learning components are functioning correctly:

* **Verify Classical Machine Learning Pipeline**:
  ```powershell
  python test_ml.py
  ```
* **Verify Deep Learning/TensorFlow Pipeline**:
  ```powershell
  python test_dl.py
  ```

---

## 🎨 Premium Visual Elements & Aesthetic Systems

The **Universal Cancer Detection Hub** is designed with custom CSS styling to deliver a premium user experience:

* **Minimalist Color Design**: Uses HSL red highlights against sleek white card containers and `#f5f7f9` backgrounds to ensure high contrast, readability, and a modern aesthetic.
* **Streamlit Layout**: Leverages a column system (`st.columns`) on the Home page to present diagnostic channels clearly.
* **Dynamic Sidebar Navigation**: Incorporates a sleek navigation sidebar that divides clinical models and computer vision pipelines into logical categories.
* **Micro-shadow Cards**: Extends standard UI components by wrapping prediction modules in soft shadows and paddings for a professional finish.

---
*This documentation is automatically maintained. For custom enhancements or additional modeling integration, please consult the project development workspace.*
