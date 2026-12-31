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

## Classifier Performance Comparison

Nine machine learning classifiers were evaluated using the same 80:20 stratified train-test split.

| Classifier | Accuracy | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 85.37% | 0.8644 | 77.04% |
| Decision Tree | 73.17% | 0.7040 | 70.40% |
| Random Forest | 82.11% | 0.8337 | 77.60% |
| KNN | 68.29% | 0.6223 | 55.23% |
| SVM | 85.37% | 0.8034 | 77.04% |
| Naive Bayes | 84.55% | 0.8368 | 76.46% |
| AdaBoost | 83.74% | 0.8384 | 76.59% |
| Gradient Boosting | 82.93% | 0.7811 | 77.46% |
| XGBoost | 85.37% | 0.8074 | 81.41% |

### Key Findings

- Logistic Regression, SVM and XGBoost achieved the joint highest accuracy of 85.37%.
- Logistic Regression achieved the highest ROC-AUC of 0.8644.
- XGBoost achieved the highest balanced accuracy of 81.41% and rejection recall of 71.05%.
- Further cross-validation and hyperparameter tuning are planned before final model selection.

### Experimental Outputs

- [Classifier Comparison Notebook](notebooks/05_classifier_comparison.ipynb)
- [Classifier Metrics Report](reports/classifier_comparison.xlsx)
- [Confusion Matrix Report](reports/confusion_matrix_comparison.xlsx)

### Visual Results

![Classifier Performance Comparison](reports/figures/classifier_comparison.png)

![Confusion Matrix Comparison](reports/figures/classifier_confusion_matrices.png)

![ROC Curve Comparison](reports/figures/roc_comparison.png)