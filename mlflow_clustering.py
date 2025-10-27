import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import mlflow
import mlflow.sklearn
import sys

# --- 1. MLflow Setup ---
# Set the tracking URI and the *correct* experiment name
# This MUST match the name in your Gradio app (app.py)
mlflow.set_tracking_uri("file:./mlruns")
EXPERIMENT_NAME = "Customer_Segmentation-End-to-End"
mlflow.set_experiment(EXPERIMENT_NAME)

print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
print(f"MLflow experiment: {EXPERIMENT_NAME}")

# --- 2. Load and Preprocess Data ---
try:
    df = pd.read_csv('CC GENERAL.csv')
except FileNotFoundError:
    print("Error: 'CC GENERAL.csv' not found.", file=sys.stderr)
    print("Please download the dataset and place it in the same directory.", file=sys.stderr)
    sys.exit(1)

# Use the robust fillna() method from your notebook (better than dropna())
df['MINIMUM_PAYMENTS'] = df['MINIMUM_PAYMENTS'].fillna(df['MINIMUM_PAYMENTS'].median())
df['CREDIT_LIMIT'] = df['CREDIT_LIMIT'].fillna(df['CREDIT_LIMIT'].median())

# Drop CUST_ID
df_features = df.drop('CUST_ID', axis=1)
print(f"Data loaded. Shape: {df_features.shape}")

# --- 3. Start a Single MLflow Run ---
# We use one run to log all 3 models and metrics
with mlflow.start_run(run_name="Complete_Segmentation_Pipeline") as run:

    print(f"Starting MLflow run: {run.info.run_id}")

    # --- 4. Scale and Log Scaler ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_features)
    
    # Log the scaler
    mlflow.sklearn.log_model(scaler, "scaler_model")
    print("Scaler model logged to MLflow.")

    # --- 5. Apply PCA and Log PCA Model ---
    # We use PCA(2) to match the pipeline your app expects
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # Log the PCA model
    mlflow.sklearn.log_model(pca, "pca_model")
    mlflow.log_param("pca_components", 2)
    print("PCA model logged to MLflow.")

    # --- 6. Apply KMeans and Log KMeans Model ---
    n_clusters = 5  # Using 5 as an example from your notebook
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=300, n_init=10, random_state=42)
    
    # Fit KMeans on the PCA-transformed data
    labels = kmeans.fit_predict(X_pca)
    
    # Log the KMeans model
    mlflow.sklearn.log_model(kmeans, "kmeans_model")
    mlflow.log_param("n_clusters", n_clusters)
    print("KMeans model logged to MLflow.")

    # --- 7. Log Metrics ---
    # Log Silhouette Score (a better metric for clustering)
    score = silhouette_score(X_pca, labels)
    mlflow.log_metric("silhouette_score", score)
    print(f"Silhouette Score: {score} logged.")

    # Log WCSS (Inertia)
    wcss = kmeans.inertia_
    mlflow.log_metric("wcss", wcss)
    print(f"WCSS (Inertia): {wcss} logged.")

    print("\n--- Training complete ---")
    print("All models (Scaler, PCA, KMeans) and metrics logged to MLflow.")
