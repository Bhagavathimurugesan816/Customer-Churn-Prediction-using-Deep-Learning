import os
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data_preprocessing import load_data, preprocess_data, get_train_test_split

def evaluate_model(data_path="churn_dataset.csv", artifact_dir="."):
    print("Loading data...")
    df = load_data(data_path)
    if df is None:
        return
    
    print("Preprocessing data (using saved artifacts)...")
    # Provide the exact same split to evaluate on the test set specifically
    X, y = preprocess_data(df, is_training=False, artifact_dir=artifact_dir)
    _, X_test, _, y_test = get_train_test_split(X, y)
    
    print("Loading model...")
    model_path = os.path.join(artifact_dir, "churn_model.keras")
    if not os.path.exists(model_path):
        print(f"Model file not found at {model_path}. Please train the model first.")
        return
        
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return
    
    print("Evaluating model on test set...")
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n=== Evaluation Metrics ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("==========================")
    
    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn (0)', 'Churn (1)'], 
                yticklabels=['No Churn (0)', 'Churn (1)'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix on Test Set')
    
    cm_path = os.path.join(artifact_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix plot saved to {cm_path}")

if __name__ == "__main__":
    evaluate_model()
