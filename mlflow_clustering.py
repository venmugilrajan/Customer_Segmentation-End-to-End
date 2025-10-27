import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Start MLflow experiment
mlflow.set_experiment("Customer Segmentation")

# Load data
data = pd.read_csv("CC GENERAL.csv")
data = data.dropna()

# Features only
X = data.drop(columns=['CUST_ID'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Start MLflow run
with mlflow.start_run():
    n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X_scaled)

    # Log parameters
    mlflow.log_param("n_clusters", n_clusters)
    
    # Log metrics
    mlflow.log_metric("inertia", kmeans.inertia_)
    
    # Log model
    mlflow.sklearn.log_model(kmeans, "kmeans_model")

    print("Model logged to MLflow!")
