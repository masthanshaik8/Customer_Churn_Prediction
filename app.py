from flask import Flask
from flask import render_template
from flask import request

from src.predict import predict_customer

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def prediction():

    try:

        data = {

            "SeniorCitizen":
            int(request.form["SeniorCitizen"]),

            "tenure":
            float(request.form["tenure"]),

            "InternetService":
            request.form["InternetService"],

            "OnlineSecurity":
            request.form["OnlineSecurity"],

            "TechSupport":
            request.form["TechSupport"],

            "Contract":
            request.form["Contract"],

            "PaperlessBilling":
            request.form["PaperlessBilling"],

            "MonthlyCharges":
            float(request.form["MonthlyCharges"]),

            "TotalCharges":
            float(request.form["TotalCharges"])
        }

        prediction, probability = predict_customer(data)

        if prediction == 1:

            result = (
                f"Customer Will Churn "
                f"(Probability: {probability:.2%})"
            )

        else:

            result = (
                f"Customer Will Stay "
                f"(Probability: {(1-probability):.2%})"
            )

        return render_template(
            "index.html",
            prediction_text=result,
            form_data=data
        )

    except Exception as e:

        return render_template(
        "index.html",
        prediction_text=f"Error: {str(e)}",
        form_data=request.form
    )


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=8000,
        debug=True
    )

