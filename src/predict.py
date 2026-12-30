import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

model = joblib.load(
    ROOT / "models" / "logistic_regression.joblib"
)

applicant = pd.DataFrame([{
    "Dependents": "1",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 5000,
    "CoapplicantIncome": 2000,
    "LoanAmount": 150,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Property_Area": "Urban"
}])

prediction = model.predict(applicant)[0]
probability = model.predict_proba(applicant)[0][1]

print("LOANXPLAIN - SEMESTER 5")
print("----------------------")

print("Predicted Status:", "Approved" if prediction == 1 else "Rejected")
print(f"Approval Probability: {probability:.2%}")
print("Academic demonstration only.")