import streamlit as st
import pandas as pd
import tensorflow as tf
from data_preprocessing import preprocess_data
import os

# Increase max elements to allow rendering large dataframes with pandas Styler
pd.set_option("styler.render.max_elements", 9999999)

st.set_page_config(page_title="Churn Predictor", layout="wide", initial_sidebar_state="expanded")

st.title("🔄 Customer Churn Prediction System")
st.markdown("Upload a customer data CSV file to predict whether they are likely to churn using our Deep Learning model.")

with st.sidebar:
    st.header("Options")
    if st.button("Generate & Use Sample Dataset"):
        from dataset_fetcher import check_and_fetch_dataset
        with st.spinner("Generating synthetic dataset..."):
            check_and_fetch_dataset("churn_dataset.csv")
        st.success("Sample dataset 'churn_dataset.csv' generated!")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

# Initialize session state for local file
if 'use_local_file' not in st.session_state:
    st.session_state.use_local_file = False

# If a real file is uploaded, reset the local file flag
if uploaded_file is not None:
    st.session_state.use_local_file = False

# If the generated sample dataset exists and the user hasn't uploaded one, provide an option to use it directly
if uploaded_file is None and os.path.exists("churn_dataset.csv"):
    if st.button("Load local 'churn_dataset.csv'"):
        st.session_state.use_local_file = True

if st.session_state.use_local_file:
    uploaded_file = "churn_dataset.csv"

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.subheader("Data Preview")
        st.dataframe(df.head())
        
        if st.button("Predict Churn", type="primary"):
            model_path = "churn_model.keras"
            if not os.path.exists(model_path) or not os.path.exists("scaler.pkl"):
                st.error("Model or preprocessing artifacts not found! Please run `python train.py` first to train and save the model.")
            else:
                with st.spinner('Preparing data and running predictions...'):
                    # Preprocess ignoring Churn column if it doesn't exist
                    X, _ = preprocess_data(df, is_training=False, artifact_dir=".")
                    model = tf.keras.models.load_model(model_path)
                    
                    predictions_prob = model.predict(X)
                    predictions = (predictions_prob > 0.5).astype(int).flatten()
                    
                    # Ensure customerID isn't lost if we drop it in preprocessing, we can get it from original df
                    results_df = df.copy()
                    results_df['Churn Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
                    results_df['Churn Probability'] = [f"{prob[0]*100:.2f}%" for prob in predictions_prob]
                    
                    st.subheader("Prediction Results")
                    # Make 'Churn Prediction' have colors
                    def color_churn(val):
                        if pd.isna(val):
                            return ''
                        if 'Yes' in str(val):
                            return 'color: red; font-weight: bold'
                        elif 'No' in str(val):
                            return 'color: green;'
                        return ''

                    cols_to_show = []
                    if 'customerID' in results_df.columns:
                        cols_to_show.append('customerID')
                    cols_to_show.extend(['Churn Prediction', 'Churn Probability'])
                    # Show some original fields
                    remaining_cols = [c for c in results_df.columns if c not in cols_to_show][:5]
                    cols_to_show.extend(remaining_cols)
                    
                    st.dataframe(results_df[cols_to_show].style.map(color_churn, subset=['Churn Prediction']))
                    
                    churn_rate = sum(predictions) / len(predictions) * 100
                    st.info(f"Predicted overall churn rate in this uploaded dataset: **{churn_rate:.2f}%**")
                    
    except Exception as e:
        st.error(f"An error occurred: {e}")
