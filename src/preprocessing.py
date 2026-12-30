import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)


def engineer_features(data):
    data = data.copy()

    data["TotalIncome"] = (
        data["ApplicantIncome"] + data["CoapplicantIncome"]
    )

    for col in [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "TotalIncome"
    ]:
        data[col] = np.log1p(data[col].astype(float))

    return data


def build_preprocessor():

    categorical_cols = [
        "Dependents", "Education",
        "Self_Employed", "Property_Area"
    ]

    numerical_cols = [
        "ApplicantIncome", "CoapplicantIncome",
        "LoanAmount", "Loan_Amount_Term",
        "TotalIncome"
    ]

    imputer = ColumnTransformer(
        transformers=[
            ("median", SimpleImputer(strategy="median"),
             ["LoanAmount"]),

            ("mode_num", SimpleImputer(strategy="most_frequent"),
             ["Loan_Amount_Term", "Credit_History"]),

            ("mode_cat", SimpleImputer(strategy="most_frequent"),
             categorical_cols),

            ("income", "passthrough",
             ["ApplicantIncome", "CoapplicantIncome"])
        ],
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),

            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_cols),

            ("binary", "passthrough", ["Credit_History"])
        ]
    )

    return Pipeline([
        ("imputation", imputer),
        ("feature_engineering",
         FunctionTransformer(engineer_features)),
        ("transformation", transformer)
    ])