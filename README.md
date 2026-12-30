# LoanXplain – Transparent Loan Approval Predictor

## Overview
LoanXplain is an Explainable AI academic project for loan
approval prediction using machine learning.

## Semester 5 Implementation
- Dataset exploration and EDA
- Data cleaning and feature engineering
- Reusable preprocessing pipeline
- Baseline Logistic Regression
- Model evaluation and prediction demonstration

## Technology Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn,
Jupyter Notebook, Git and GitHub.

## Datasets
- [Kaggle Loan Prediction](https://www.kaggle.com/datasets/ninzaami/loan-predication)
- [UCI German Credit](https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data)

## Baseline Model Results

| Metric | Score |
|---|---:|
| Accuracy | 85.37% |
| Precision | 83.17% |
| Recall | 98.82% |
| F1 Score | 90.32% |
| ROC-AUC | 0.8644 |

## Setup

1. Create a Python 3.10 environment.
2. Install requirements using `pip install -r requirements.txt`.
3. Download the datasets and create the required directories.
4. Save the Kaggle CSV as `data/raw/loan_prediction.csv`.
5. Extract the UCI dataset into `data/raw/german_credit/`.
6. Create `data/processed/` and `models/`.
7. Execute the notebooks in numerical order.

## Run Prediction Demo

After training and saving the model, run:

`python -m src.predict`

## Future Scope
- Semester 6: XGBoost, SHAP, LIME and MLflow.
- Semester 7: Flask REST API and integration testing.
- Semester 8: Cloud deployment and final system evaluation.

## Disclaimer
This project is intended for academic purposes only and
is not validated for real-world lending decisions.