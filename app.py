import gradio as gr
import mlflow
import mlflow.sklearn  # We need this to load models that don't have a 'predict' function
import numpy as np
import pandas as pd
import sys

# --- 1. MLflow Setup ---
# Set the tracking URI to find the logged models
TRACKING_URI = "file:./mlruns"
mlflow.set_tracking_uri(TRACKING_URI)
EXPERIMENT_NAME = "Customer_Segmentation-End-to-End"

print(f"Loading models from MLflow experiment: {EXPERIMENT_NAME}")

# --- 2. Load the Latest Models from MLflow ---
try:
    # Find the experiment
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise Exception(f"Experiment '{EXPERIMENT_NAME}' not found. Make sure the name is correct.")

    # Search for the latest run in this experiment
    # This is the run you just created with `python app.py`
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=1,
        order_by=["start_time DESC"]
    )
    
    if len(runs) == 0:
        raise Exception(f"No runs found in experiment '{EXPERIMENT_NAME}'.")

    latest_run_id = runs.iloc[0].run_id
    print(f"Found latest run with ID: {latest_run_id}")

    # Define model URIs from the latest run
    scaler_uri = f"runs:/{latest_run_id}/scaler_model"
    pca_uri = f"runs:/{latest_run_id}/pca_model"
    kmeans_uri = f"runs:/{latest_run_id}/kmeans_model"

    # Load the models
    # We use mlflow.sklearn.load_model because your logs showed that
    # the scaler and PCA models were not logged with the 'python_function' flavor.
    print(f"Loading scaler from: {scaler_uri}")
    scaler = mlflow.sklearn.load_model(scaler_uri)
    
    print(f"Loading PCA from: {pca_uri}")
    pca = mlflow.sklearn.load_model(pca_uri)
    
    print(f"Loading KMeans from: {kmeans_uri}")
    kmeans = mlflow.sklearn.load_model(kmeans_uri)
    
    print("Successfully loaded Scaler, PCA, and KMeans models.")

except Exception as e:
    print(f"Error loading models from MLflow: {e}", file=sys.stderr)
    print("Please ensure you have run the training script (app.py) at least once to log the models.", file=sys.stderr)
    sys.exit(1)


# --- 3. Define the Prediction Function ---
# This function will be called by the Gradio interface.
# It must accept 17 arguments, one for each feature.
def predict_cluster(
    balance, balance_frequency, purchases, oneoff_purchases,
    installments_purchases, cash_advance, purchases_frequency,
    oneoff_purchases_frequency, purchases_installments_frequency,
    cash_advance_frequency, cash_advance_trx, purchases_trx,
    credit_limit, payments, minimum_payments, prc_full_payment, tenure
):
    try:
        # 1. Collect all inputs into a list
        # The order must match the training data (df_features in your app.py)
        input_data = [
            balance, balance_frequency, purchases, oneoff_purchases,
            installments_purchases, cash_advance, purchases_frequency,
            oneoff_purchases_frequency, purchases_installments_frequency,
            cash_advance_frequency, cash_advance_trx, purchases_trx,
            credit_limit, payments, minimum_payments, prc_full_payment, tenure
        ]
        
        # 2. Convert to float and reshape for the scaler
        # The scaler expects a 2D array, so we reshape (1, -1) for a single sample
        input_array = np.array(input_data, dtype=float).reshape(1, -1)
        
        # 3. Apply the full prediction pipeline
        scaled_data = scaler.transform(input_array)
        pca_data = pca.transform(scaled_data)
        cluster = kmeans.predict(pca_data)
        
        # 4. Return the result as a user-friendly string
        return f"Predicted Cluster: {cluster[0]}"
    
    except Exception as e:
        return f"Error during prediction: {e}"


# --- 4. Define the Input Features for Gradio ---
# These must match the 17 features used for training (all columns from
# 'CC GENERAL.csv' except 'CUST_ID')
feature_names = [
    "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
    "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"
]

# Create a list of Gradio input components
# We use gr.Number() for all features and default them to 0.0
inputs = [gr.Number(label=name, value=0.0) for name in feature_names]

# --- 5. Create and Launch the Gradio Interface ---
iface = gr.Interface(
    fn=predict_cluster,  # The prediction function to call
    inputs=inputs,       # The list of 17 input components
    outputs=gr.Textbox(label="Prediction"), # A simple textbox for the output
    title="Customer Segmentation (KMeans)",
    description="Enter the customer features to predict their segment. Models are loaded from the latest MLflow run."
)

if __name__ == "__main__":
    print("Launching Gradio interface... (Access at http://127.0.0.1:7860 or a public link if sharing is enabled)")
    iface.launch()
