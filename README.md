# Customer Churn Prediction System

## Project Overview
Customer Churn Prediction System is a Machine Learning web application that predicts whether a customer is likely to leave a telecom service provider based on customer behavior, service usage, and billing information.

The project uses the IBM Telco Customer Churn Dataset and applies machine learning techniques to identify customers who are at risk of churn. This helps organizations improve customer retention and reduce revenue loss.

## Features
* Data Preprocessing
* Feature Engineering
* Exploratory Data Analysis (EDA)
* Machine Learning Model Training
* Model Comparison
* Churn Probability Prediction
* Flask Web Application
* User-Friendly Interface
* Real-Time Predictions

## Dataset
Dataset Used:
IBM Telco Customer Churn Dataset

Target Variable:
Churn
* Yes = Customer Will Churn
* No = Customer Will Stay

## Selected Features
The model uses the following important features:
1. SeniorCitizen
2. tenure
3. InternetService
4. OnlineSecurity
5. TechSupport
6. Contract
7. PaperlessBilling
8. MonthlyCharges
9. TotalCharges

## Technologies Used
### Programming Language
* Python

### Libraries
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Joblib
* Flask

### Frontend
* HTML
* CSS

### Deployment
* Flask

## Project Structure
Customer_Churn_Prediction/
│
├── artifacts/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   └── features.pkl
│
├── data/
│   └── customer_churn.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── templates/
│   └── index.html
│
├── app.py
│
├── requirements.txt
│
└── README.md


## Installation
### Step 1: Clone Repository
bash
git clone <repository-url>
cd Customer_Churn_Prediction

### Step 2: Create Virtual Environment
bash
python -m venv venv

### Step 3: Activate Environment
Windows:
bash
venv\Scripts\activate

Linux / Mac:
bash
source venv/bin/activate

### Step 4: Install Dependencies
bash
pip install -r requirements.txt

## Model Training
Run:
bash
python src/train_model.py


After training, the following files will be generated:
artifacts/
├── model.pkl
├── scaler.pkl
├── encoders.pkl
└── features.pkl

## Run Application
Start Flask Server:
bash
python app.py

Open Browser:
http://127.0.0.1:8000

## Example Input
Senior Citizen     : Yes
Tenure             : 1
Internet Service   : Fiber optic
Online Security    : No
Tech Support       : No
Contract           : Month-to-month
Paperless Billing  : Yes
Monthly Charges    : 99.99
Total Charges      : 99.99

## Example Output
Customer Will Churn

Probability: 87.45%



## Machine Learning Workflow
Dataset
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Encoding
   ↓
Scaling
   ↓
Train-Test Split
   ↓
Model Training
   ↓
Prediction
   ↓
Flask Deployment


## Models Used
* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier

The best-performing model is saved and used for prediction.

## Future Enhancements
* Streamlit Deployment
* Docker Containerization
* Cloud Deployment
* User Authentication
* Database Integration
* Advanced Analytics Dashboard
* Customer Retention Recommendations

## Results
The developed system successfully predicts customer churn using key customer attributes and provides probability-based predictions that help businesses identify high-risk customers and improve retention strategies.

## Author
Masthan Shaik

B.Tech – Computer Science Engineering

Skills: Python | Machine Learning | Flask | SQL | Data Science | GitHub

LinkedIn: https://www.linkedin.com/in/masthan-shaik-a8a99739b

Email: shaikmasthan7337@gmail.com(mail to:shaikmasthan7337@gmail.com)


