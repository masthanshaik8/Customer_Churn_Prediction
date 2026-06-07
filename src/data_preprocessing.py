import pandas as pd
import joblib
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def preprocess_data(file_path):

    df = pd.read_csv(file_path)

    df.replace(" ", pd.NA, inplace=True)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df["TotalCharges"].fillna(
        df["TotalCharges"].median(),
        inplace=True
    )

    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    selected_features = [
        "SeniorCitizen",
        "tenure",
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
        "Contract",
        "PaperlessBilling",
        "MonthlyCharges",
        "TotalCharges"
    ]

    X = df[selected_features]

    y = df["Churn"]

    categorical_columns = [
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
        "Contract",
        "PaperlessBilling"
    ]

    encoders = {}

    for col in categorical_columns:

        encoder = LabelEncoder()

        X[col] = encoder.fit_transform(
            X[col].astype(str)
        )

        encoders[col] = encoder

    os.makedirs(
        "artifacts",
        exist_ok=True
    )

    joblib.dump(
        encoders,
        "artifacts/encoders.pkl"
    )

    joblib.dump(
        selected_features,
        "artifacts/features.pkl"
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    joblib.dump(
        scaler,
        "artifacts/scaler.pkl"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
