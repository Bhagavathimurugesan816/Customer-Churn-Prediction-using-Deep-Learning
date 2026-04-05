import pandas as pd
import os
import numpy as np

def check_and_fetch_dataset(file_path="churn_dataset.csv"):
    if not os.path.exists(file_path):
        print(f"Dataset not found at {file_path}. Generating a synthetic dataset for demonstration...")
        # Generate synthetic dataset mimicking the Telco Customer Churn dataset
        np.random.seed(42)
        n_samples = 1500
        data = {
            'customerID': [f'CUST_{i:04d}' for i in range(n_samples)],
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'SeniorCitizen': np.random.choice([0, 1], n_samples),
            'Partner': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['Yes', 'No'], n_samples),
            'tenure': np.random.randint(0, 73, n_samples), # 0 means new
            'PhoneService': np.random.choice(['Yes', 'No'], n_samples),
            'MultipleLines': np.random.choice(['No phone service', 'No', 'Yes'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'OnlineBackup': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'DeviceProtection': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'StreamingMovies': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n_samples),
            'MonthlyCharges': np.round(np.random.uniform(18.0, 120.0, n_samples), 2),
            'TotalCharges': np.round(np.random.uniform(18.0, 8000.0, n_samples), 2),
            'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.26, 0.74]) # 26% churn rate
        }
        df = pd.DataFrame(data)
        
        # Introduce a few ' ' in TotalCharges to simulate real world missing data
        bad_indices = np.random.choice(df.index, size=10, replace=False)
        df.loc[bad_indices, 'TotalCharges'] = ' '

        df.to_csv(file_path, index=False)
        print(f"Synthetic dataset created and saved to {file_path}.")
    else:
        print(f"Dataset found at {file_path}.")

if __name__ == "__main__":
    check_and_fetch_dataset()
