import pandas as pd
import joblib

# Load Models
risk_model = joblib.load("./model/lending_risk_model.pkl")
loan_model = joblib.load("./model/loan_prediction_model.pkl")
encoders = joblib.load("./model/label_encoders.pkl")

def predict(data):
    df = pd.DataFrame([data])

    # Label Encoding
    for col, encoder in encoders.items():
        if col in df.columns():
            df[col] = encoder.transform(df[col].astype(str))

    # Risk Prediction
    risk_prediction = risk_model.predict(df)[0]

    # Loan Prediction
    loan_prediction = loan_model.predict(df)[0]

    return {
        "Risk_Level": risk_prediction,
        "Loan_Approval" : loan_prediction
    }