# Explicación de Churn con XGBoost y ML

Pipeline *end-to-end* de clasificación supervisada para predicción de fuga de clientes (*Churn*), integrando interpretabilidad mediante valores **SHAP** y despliegue como microservicio REST con **FastAPI**.

![SHAP Summary](assets/shap_summary.png)

## Arquitectura del Proyecto
1. **`src/train.py`**: Entrenamiento estratificado con `XGBoost`, evaluación ROC-AUC y generación de explicabilidad global (`assets/shap_summary.png`).
2. **`src/api.py`**: Endpoint `/predict` que devuelve tanto la probabilidad de fuga como los **3 factores principales (SHAP)** que explican el riesgo de ese cliente puntual.

## Ejecución Rápida
`pip install -r requirements.txt`  
`python src/train.py`  
`uvicorn src.api:app --reload`

Abre `http://127.0.0.1:8000/docs` en tu navegador para probar la API interactiva (Swagger UI).
