import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

artifact = joblib.load("models/xgb_churn.joblib")
model = artifact["model"]
features = artifact["features"]
explainer = shap.TreeExplainer(model)

app = FastAPI(title="Customer Churn Prediction & Explainability API", version="1.0.0")


class CustomerPayload(BaseModel):
    tenure_months: int = Field(..., ge=0, examples=[6])
    monthly_spend: float = Field(..., ge=0, examples=[125.5])
    support_tickets: int = Field(..., ge=0, examples=[4])
    days_since_last_login: int = Field(..., ge=0, examples=[28])
    contract_annual: int = Field(..., ge=0, le=1, examples=[0])


@app.post("/predict")
def predict_churn(customer: CustomerPayload):
    df_input = pd.DataFrame([customer.model_dump()])[features]
    prob = float(model.predict_proba(df_input)[0, 1])
    shap_vals = explainer.shap_values(df_input)[0]

    top_drivers = sorted(
        zip(features, shap_vals), key=lambda x: abs(x[1]), reverse=True
    )[:3]

    return {
        "churn_probability": round(prob, 4),
        "high_risk": prob >= 0.5,
        "top_shap_drivers": [
            {"feature": name, "impact_log_odds": round(float(val), 4)}
            for name, val in top_drivers
        ],
    }
