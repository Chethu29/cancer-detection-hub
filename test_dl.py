import os
import numpy as np

def test_dl_models():
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow not installed.")
        return

    organs = ["Skin", "Brain", "Kidney", "Liver", "Colon"]
    
    # create a dummy image array
    dummy_img = np.random.rand(1, 128, 128, 3)

    for organ in organs:
        print(f"Testing {organ} model...")
        m_path = f'models/{organ.lower()}_cancer_model.h5'
        if os.path.exists(m_path):
            try:
                model = tf.keras.models.load_model(m_path)
                pred = model.predict(dummy_img)
                idx = np.argmax(pred[0])
                print(f"  Success: prediction {idx}")
            except Exception as e:
                print(f"  Error: {e}")
        else:
            print(f"  Model not found: {m_path}")

test_dl_models()
