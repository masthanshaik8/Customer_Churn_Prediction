import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

from data_preprocessing import preprocess_data


# Load Dataset
X_train, X_test, y_train, y_test = preprocess_data(
    "data/customer_churn.csv"
)

print("Training Started...")

# Logistic Regression
lr = LogisticRegression(
    max_iter=1000
)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    lr_pred
)

print(
    "Logistic Regression Accuracy:",
    lr_accuracy
)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print(
    "Random Forest Accuracy:",
    rf_accuracy
)

# XGBoost
xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(
    X_train,
    y_train
)

xgb_pred = xgb.predict(
    X_test
)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_pred
)

print(
    "XGBoost Accuracy:",
    xgb_accuracy
)

# Select Best Model
best_model = xgb

# Save Model
os.makedirs(
    "artifacts",
    exist_ok=True
)

joblib.dump(
    best_model,
    "artifacts/model.pkl"
)

print("\nModel Saved Successfully")
print("Location: artifacts/model.pkl")