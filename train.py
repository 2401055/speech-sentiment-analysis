import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import os

def build_model(input_shape, num_classes):
    """
    Build a CNN model for MFCC classification.
    Architecture: Conv2D -> ReLU -> MaxPooling -> Conv2D -> ReLU -> MaxPooling -> Flatten -> Dense -> Softmax
    """
    model = models.Sequential([
        # First Convolutional Block
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train():
    # Load data
    if not os.path.exists("X.npy") or not os.path.exists("y.npy"):
        print("Data files not found. Please run generate_data.py first.")
        return

    X = np.load("X.npy")
    y = np.load("y.npy")
    
    # Reshape X for CNN (samples, height, width, channels)
    # MFCCs are (40, 100), so we add a channel dimension
    X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build and train model
    input_shape = (X.shape[1], X.shape[2], 1)
    num_classes = 3 # Positive, Negative, Neutral
    
    model = build_model(input_shape, num_classes)
    model.summary()
    
    print("Starting training...")
    model.fit(X_train, y_train, epochs=20, batch_size=8, validation_data=(X_test, y_test))
    
    # Save model
    model.save("model.h5")
    print("Model saved as model.h5")

if __name__ == "__main__":
    train()
