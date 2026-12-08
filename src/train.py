import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier


def generate_customer_data(n_samples: int = 3500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 72, n_samples)
    monthly_spend = rng.uniform(15, 180, n_samples).round(2)
    support_tickets = rng.poisson(1.8, n_samples)
    days_since_last_login = rng.integers(0, 60, n_samples)
    contract_annual = rng.binomial(1, 0.45, n_samples)

    logit = (
        -1.6
        - 0.045 * tenure_months
        + 0.012 * monthly_spend
        + 0.55 * support_tickets
        + 0.04 * days_since_last_login
        - 1.35 * contract_annual
    )
    probs = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "days_since_last_login": days_since_last_login,
            "contract_annual": contract_annual,
            "churn": churn,
        }
    )


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    df = generate_customer_data()
    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds_proba = model.predict_proba(X_test)[:, 1]
    preds = (preds_proba >= 0.5).astype(int)

    print(f"ROC-AUC Test: {roc_auc_score(y_test, preds_proba):.4f}")
    print(classification_report(y_test, preds))

    joblib.dump({"model": model, "features": list(X.columns)}, "models/xgb_churn.joblib")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    plt.figure(figsize=(9, 5))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig("assets/shap_summary.png", dpi=150)
    plt.close()
    print("Modelo guardado en models/xgb_churn.joblib y grafico en assets/shap_summary.png")


if __name__ == "__main__":
    main()
