import gradio as gr
import joblib  # Use joblib to load .pkl files
import numpy as np
import sys

# --- 1. Load Models from .pkl Files ---
print("Loading models from .pkl files...")
try:
    # Load the .pkl files from your project folder
    scaler = joblib.load("scaler.pkl")
    pca = joblib.load("pca.pkl")
    kmeans = joblib.load("kmeans_model.pkl")
    
    print("Successfully loaded scaler.pkl, pca.pkl, and kmeans_model.pkl.")

except FileNotFoundError as e:
    print(f"Error: Could not find model file: {e}", file=sys.stderr)
    print("Please make sure 'scaler.pkl', 'pca.pkl', and 'kmeans_model.pkl' are in the same folder as app.py.", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"Error loading models: {e}", file=sys.stderr)
    sys.exit(1)


# --- 2. Define the Prediction Function ---
def predict_cluster(
    balance, balance_frequency, purchases, oneoff_purchases,
    installments_purchases, cash_advance, purchases_frequency,
    oneoff_purchases_frequency, purchases_installments_frequency,
    cash_advance_frequency, cash_advance_trx, purchases_trx,
    credit_limit, payments, minimum_payments, prc_full_payment, tenure
):
    try:
        # 1. Collect all 17 inputs
        input_data = [
            balance, balance_frequency, purchases, oneoff_purchases,
            installments_purchases, cash_advance, purchases_frequency,
            oneoff_purchases_frequency, purchases_installments_frequency,
            cash_advance_frequency, cash_advance_trx, purchases_trx,
            credit_limit, payments, minimum_payments, prc_full_payment, tenure
        ]
        
        # 2. Convert to numpy array
        input_array = np.array(input_data, dtype=float).reshape(1, -1)
        
        # 3. Apply the full pipeline
        scaled_data = scaler.transform(input_array)
        pca_data = pca.transform(scaled_data)
        cluster = kmeans.predict(pca_data)
        
        # 4. Return the result
        return f"Predicted Cluster: {cluster[0]}"
    
    except Exception as e:
        return f"Error during prediction: {e}"


# --- 3. Define the Gradio UI ---
feature_names = [
    "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
    "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"
]

inputs = [gr.Number(label=name, value=0.0) for name in feature_names]

# --- 4. Launch the App ---
iface = gr.Interface(
    fn=predict_cluster,
    inputs=inputs,
    outputs=gr.Textbox(label="Prediction"),
    title="Customer Segmentation (KMeans)",
    description="Enter customer features to predict their segment."
)

if __name__ == "__main__":
    print("Launching Gradio interface...")
    iface.launch()

