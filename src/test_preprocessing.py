import pandas as pd

df = pd.read_csv("customer_churn.csv")

print(df.columns.tolist())



from src.data_preprocessing import preprocess_data

X_train, X_test, y_train, y_test = preprocess_data(
    "customer_churn.csv"
)

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)
print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)