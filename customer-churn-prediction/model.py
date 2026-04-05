import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, ReLU, Input

def create_model(input_dim):
    """
    Creates and compiles a Multi-Layer Perceptron (MLP) for binary classification.
    - At least 2 hidden layers with ReLU activation
    - Output layer with sigmoid activation
    - Adam optimizer and binary cross-entropy loss
    """
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64),
        ReLU(),
        Dense(32),
        ReLU(),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model
