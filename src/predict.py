import pandas as pd
import joblib

model = joblib.load(
    "artifacts/model.pkl"
)

scaler = joblib.load(
    "artifacts/scaler.pkl"
)

encoders = joblib.load(
    "artifacts/encoders.pkl"
)

features = joblib.load(
    "artifacts/features.pkl"
)


def predict_customer(data):

    df = pd.DataFrame([data])

    for col in encoders:

        df[col] = encoders[col].transform(
            df[col].astype(str)
        )

    df = df[features]

    scaled_data = scaler.transform(df)

    prediction = model.predict(
        scaled_data
    )[0]

    probability = model.predict_proba(
        scaled_data
    )[0][1]

    return prediction, probability