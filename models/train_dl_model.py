import tensorflow as tf
from tensorflow.keras import layers, models
import os

def build_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def save_all_dl():
    os.makedirs('models', exist_ok=True)
    organs = ['skin', 'kidney', 'liver', 'brain', 'colon']
    for organ in organs:
        model = build_cnn()
        model.save(f'models/{organ}_cancer_model.h5')
        print(f"DL Model for {organ} saved.")

if __name__ == "__main__":
    save_all_dl()
