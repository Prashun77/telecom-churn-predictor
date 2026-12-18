from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None

    if request.method == "POST":
        
        tenure = float(request.form["tenure"])
        monthly_charges = float(request.form["monthly_charges"])
        total_charges = float(request.form["total_charges"])
        contract = request.form["contract"]

        input_data = pd.DataFrame(columns=model_columns)
        input_data.loc[0] = 0

        input_data.at[0, "tenure"] = tenure
        input_data.at[0, "MonthlyCharges"] = monthly_charges
        input_data.at[0, "TotalCharges"] = total_charges

        if contract == "One year" and "Contract_One year" in model_columns:
            input_data.at[0, "Contract_One year"] = 1
        elif contract == "Two year" and "Contract_Two year" in model_columns:
            input_data.at[0, "Contract_Two year"] = 1

        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        probability = round(prob * 100, 1)
        prediction = "HIGH RISK: Likely to Leave" if pred == 1 else "LOW RISK: Likely to Stay"

    return render_template("index.html", prediction=prediction, probability=probability)

if __name__ == "__main__":
    app.run(debug=True)