import os
import matplotlib.pyplot as plt
from data_preprocessing import load_data, preprocess_data, get_train_test_split
from model import create_model

def train_and_save_model(data_path="churn_dataset.csv", artifact_dir=".", epochs=50, batch_size=32):
    print("Loading data...")
    df = load_data(data_path)
    if df is None:
        return
    
    print("Preprocessing data...")
    X, y = preprocess_data(df, is_training=True, artifact_dir=artifact_dir)
    if X is None or y is None:
        return
    
    print("Splitting data into train/validation sets...")
    X_train, X_val, y_train, y_val = get_train_test_split(X, y)
    
    print(f"Input dimension for model: {X_train.shape[1]}")
    model = create_model(input_dim=X_train.shape[1])
    
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Save the model
    model_path = os.path.join(artifact_dir, "churn_model.keras")
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Plot training & validation accuracy and loss
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    
    ax[0].plot(history.history['accuracy'], label='Train Accuracy')
    ax[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    ax[0].set_title('Model Accuracy')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Accuracy')
    ax[0].legend()
    
    ax[1].plot(history.history['loss'], label='Train Loss')
    ax[1].plot(history.history['val_loss'], label='Val Loss')
    ax[1].set_title('Model Loss')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Loss')
    ax[1].legend()
    
    plot_path = os.path.join(artifact_dir, "training_history.png")
    plt.savefig(plot_path)
    print(f"Training history plot saved to {plot_path}")

if __name__ == "__main__":
    train_and_save_model()
