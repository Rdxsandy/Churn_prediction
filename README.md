# Customer-Churn-Model

🏦 Customer Churn Prediction (Banking Sector)

This project focuses on predicting customer churn for a bank operating across France, Spain, and Germany using machine learning models.
The dataset (sourced from Kaggle) contains 10,000 customer records and 13 variables.

🔑 Key Steps

# Data Preprocessing
Removed irrelevant variables: RowNumber, CustomerId, Surname
One-hot encoded categorical variables (Geography, Gender)
Standardized features using StandardScaler()

# Modeling
Trained and compared 5 machine learning models
Dataset split into 80:20 train-test ratio
Applied GridSearchCV with cross-validation for hyperparameter tuning
Evaluated models using F1 Score, ROC Curve, and AUC

# Deployment
Best-performing model: XGBoost
Saved pipeline as a .pkl file with preprocessing steps
Built a Streamlit GUI for user-friendly predictions
Deployed via GitHub + Streamlit Cloud

# Tech Stack
Python (Pandas, NumPy, Scikit-learn, XGBoost)
Joblib (Model export & import)
Streamlit (GUI & deployment)

📌 Features
Upload customer details and predict churn probability

Interactive and easy-to-use Streamlit web interface

End-to-end ML workflow from data preprocessing → model training → deployment
