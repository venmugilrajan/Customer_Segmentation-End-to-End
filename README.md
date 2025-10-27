# Customer Segmentation using K-Means Clustering

This project performs end-to-end customer segmentation on credit card usage data. It uses a K-Means clustering algorithm to group customers into distinct segments based on their spending habits and other features.

The project includes:

Exploratory Data Analysis (EDA) in a Jupyter Notebook.

A complete data preprocessing pipeline (scaling, PCA for dimensionality reduction).

K-Means model training and saving.

An interactive web application built with Gradio to predict the cluster for a new customer.

## 🚀 Live Demo

You can try the live application on Hugging Face Spaces:
https://huggingface.co/spaces/venmugilrajan/CUSTOMER_SEGMENTATION_END_TO_END_CLUSTERING

🛠️ Tech Stack

Python 3.10+

Pandas: For data manipulation and analysis.

Scikit-learn: For data preprocessing (StandardScaler, PCA) and clustering (KMeans).

Gradio: To create the interactive web UI.

MLflow (optional): Used in the training script for experiment tracking.

Jupyter Notebook: For EDA and model development.

## 📁 File Structure

.
├── app.py                   # The Gradio web application (loads .pkl models)
├── kmeans_model.pkl         # Pre-trained K-Means model
├── pca.pkl                  # Pre-trained PCA transformer
├── scaler.pkl               # Pre-trained StandardScaler
├── requirements.txt         # Python package dependencies
├── mlflow_clustering.py     # Script used to train the models
├── code.ipynb               # Jupyter Notebook with EDA and model prototyping
├── CC GENERAL.csv           # The raw dataset
├── LICENSE                  # MIT License
└── README.md                # This file


## ⚙️ How to Run Locally

You can run the Gradio application on your local machine.

1. Clone the Repository

git clone [https://github.com/your-username/your-repository-name.git](https://github.com/your-username/your-repository-name.git)
cd your-repository-name


2. Create a Virtual Environment (Recommended)

python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate


3. Install Dependencies

Install all the required packages from requirements.txt.

pip install -r requirements.txt


4. Run the Gradio App

The app.py script loads the pre-trained .pkl models and starts the web server.

python app.py


Open your browser and go to the local URL (usually http://127.0.0.1:7860).

## 🔄 Model Training

The scaler.pkl, pca.pkl, and kmeans_model.pkl files in this repository are pre-trained.

If you want to re-train the models, you can run the mlflow_clustering.py script. This script will:

Read CC GENERAL.csv.

Preprocess the data.

Train the StandardScaler, PCA, and KMeans models.

Log the models using MLflow (which creates the mlruns directory).

Note: The current app.py is set up to load the simple .pkl files, not to read from the mlruns directory. To use a newly trained model, you would need to modify the training script to save the models as .pkl files (using joblib.dump) or update app.py to read from the mlruns directory.