# Customer Churn Prediction

A Streamlit application that uses a deep-learning classification model to predict whether customers are likely to churn.

## Features

- Predicts churn from customer CSV data
- Handles categorical features with one-hot encoding
- Scales numerical features with `StandardScaler`
- Displays churn predictions and probabilities
- Includes model evaluation metrics and a confusion matrix
- Generates a synthetic dataset when the default dataset is unavailable

## Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn

## Project Structure

```text
customer-churn-prediction/
├── app.py                  # Streamlit prediction interface
├── churn_dataset.csv       # Dataset used for training and evaluation
├── data_preprocessing.py   # Cleaning, encoding, scaling, and data splitting
├── dataset_fetcher.py      # Synthetic dataset generator
├── evaluate.py             # Model evaluation and confusion matrix generation
├── model.py                # Neural network definition
├── train.py                # Model training and artifact generation
├── requirements.txt        # Python dependencies
├── churn_model.keras       # Saved trained model
├── scaler.pkl              # Saved numerical feature scaler
├── encoded_columns.pkl     # Saved encoded feature names
└── num_cols.pkl            # Saved numerical feature names
```

## Installation

```bash
git clone https://github.com/Bhagavathimurugesan816/Customer-Churn-Prediction-using-Deep-Learning.git
cd Customer-Churn-Prediction-using-Deep-Learning/customer-churn-prediction
python -m venv venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit app from the project directory:

```bash
streamlit run app.py
```

Upload a customer CSV file, preview the data, and select **Predict Churn**. The uploaded data should contain the same feature columns used during training. The `Churn` column is optional for prediction and should contain `Yes` or `No` values when training or evaluating.

## Train the Model

```bash
python train.py
```

This creates or updates `churn_model.keras`, `scaler.pkl`, `encoded_columns.pkl`, `num_cols.pkl`, and `training_history.png`.

## Evaluate the Model

```bash
python evaluate.py
```

Evaluation uses an 80/20 split and reports accuracy, precision, recall, F1-score, and a confusion matrix saved as `confusion_matrix.png`.

## Notes

This project is intended for learning and demonstration. Predictions should be validated with representative customer data before being used for business decisions.