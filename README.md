California Housing Price Prediction Model
📌 Overview

This project is a Machine Learning model built to predict median house prices in California based on various housing and geographical features.
It demonstrates an end-to-end ML workflow — from data preprocessing and feature engineering to model training, evaluation, and deployment-ready inference.

🚀 Features

📊 Exploratory Data Analysis (EDA): Understand trends and correlations in the California housing dataset.

🧹 Data Preprocessing Pipeline: Handles missing values, scales numerical data, and encodes categorical attributes automatically.

🌲 Model Training: Uses a Random Forest Regressor for accurate and robust predictions.

⚙️ Scikit-learn Pipelines: Ensures a clean, modular, and reproducible ML workflow.

💾 Model Saving & Loading: Uses Joblib to save and reuse the trained model without retraining.

📈 Automated Inference: Loads new data (input.csv) and outputs predictions (output.csv).

🧠 Technologies Used

Python 🐍

Pandas, NumPy

Scikit-learn

Joblib

Matplotlib / Seaborn (optional for EDA)

🧩 Project Workflow

Data Loading: Reads the California housing dataset (housing.csv).

Stratified Sampling: Maintains balanced income categories in train/test sets.

Pipeline Creation: Prepares numerical and categorical data using ColumnTransformer.

Model Training: Fits a RandomForestRegressor on processed data.

Model Persistence: Saves both model and preprocessing pipeline using Joblib.

Inference: Loads saved files and predicts house prices for unseen data.

📂 File Structure
│
├── main.py                # Main project script
├── housing.csv            # Dataset
├── input.csv              # Test data (for predictions)
├── output.csv             # Predictions output file
├── model.pkl              # Saved Random Forest model
├── pipeline.pkl           # Saved preprocessing pipeline
└── README.md              # Project documentation

⚡ How to Run

Clone the repository:

git clone https://github.com/yourusername/california-housing-ml.git
cd california-housing-ml


Install dependencies:

pip install -r requirements.txt


Run the project:

python main.py


View predictions in:

output.csv

📊 Results

The model predicts median house values for California districts using features like:

Median income

Housing median age

Total rooms, bedrooms, population

Latitude, longitude, and ocean proximity
