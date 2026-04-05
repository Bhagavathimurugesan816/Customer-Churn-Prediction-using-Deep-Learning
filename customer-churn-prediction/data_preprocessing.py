import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path="churn_dataset.csv"):
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"Error: {file_path} not found. Please ensure the dataset exists.")
        return None

def preprocess_data(df, is_training=True, artifact_dir="."):
    """
    Preprocess the data. If is_training=True, fit the scalers/encoders and save them.
    If is_training=False, load the saved scalers/encoders.
    """
    # 1. Handle missing values
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
        # fallback if mean() throws because all are nan
        df['TotalCharges'].fillna(0, inplace=True)
    
    # 2. Drop unnecessary columns
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        
    # Separate features and target
    X = df.drop('Churn', axis=1) if 'Churn' in df.columns else df.copy()
    y = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0) if 'Churn' in df.columns else None

    # Identify categorical and numerical columns
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object', 'category']).columns.tolist()
    
    scaler_path = os.path.join(artifact_dir, 'scaler.pkl')
    cols_path = os.path.join(artifact_dir, 'encoded_columns.pkl')
    num_cols_path = os.path.join(artifact_dir, 'num_cols.pkl')
    
    if is_training:
        scalers = {}
        # One-Hot Encoding
        X_encoded = pd.get_dummies(X, columns=cat_cols)
        encoded_cols = X_encoded.columns.tolist()
        
        # Scaling
        scaler = StandardScaler()
        if len(num_cols) > 0:
            X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])
        
        # Save artifacts
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        with open(cols_path, 'wb') as f:
            pickle.dump(encoded_cols, f)
        with open(num_cols_path, 'wb') as f:
            pickle.dump(num_cols, f)
            
    else:
        # Load artifacts
        try:
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            with open(cols_path, 'rb') as f:
                encoded_cols = pickle.load(f)
            with open(num_cols_path, 'rb') as f:
                num_cols = pickle.load(f)
        except Exception as e:
            print("Could not load preprocessing artifacts:", e)
            return None, None
            
        X_encoded = pd.get_dummies(X, columns=cat_cols)
        # Ensure all training columns are present, fill missing ones with 0
        X_encoded = X_encoded.reindex(columns=encoded_cols, fill_value=0)
        
        if len(num_cols) > 0:
            X_encoded[num_cols] = scaler.transform(X_encoded[num_cols])
        
    # Return as float32 for typical deep learning consumption
    return X_encoded.values.astype('float32'), (y.values.astype('float32') if y is not None else None)

def get_train_test_split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
