

from pathlib import Path

import joblib
import pandas as pd
import shap

from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi import UploadFile, File, HTTPException
from io import BytesIO
import pandas as pd


# --------------------------------------------------
# LOAD SAVED MODEL AND PREPROCESSOR
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "churn_model.pkl")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")


# --------------------------------------------------
# CREATE SHAP EXPLAINER
# --------------------------------------------------

explainer = shap.TreeExplainer(model)

try:
    feature_names = preprocessor.get_feature_names_out().tolist()
except Exception:
    feature_names = None


# --------------------------------------------------
# CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ChurnGuard API",
    description="Customer Churn Prediction & Explainable AI API",
    version="2.0.0"
)


# --------------------------------------------------
# CUSTOMER INPUT SCHEMA
# --------------------------------------------------

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to ChurnGuard API",
        "status": "running"
    }


# --------------------------------------------------
# CUSTOMER CHURN PREDICTION + SHAP EXPLANATION
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame(
        [customer.model_dump()]
    )

    # Apply the saved preprocessing pipeline
    processed_data = preprocessor.transform(customer_data)

    # Convert sparse matrix to dense if necessary
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    # Generate prediction
    probability = float(
        model.predict_proba(processed_data)[0][1]
    )

    prediction = int(
        model.predict(processed_data)[0]
    )

    # Calculate SHAP explanation for this customer
    shap_explanation = explainer(
        processed_data,
        check_additivity=False
    )

    shap_values = shap_explanation.values

    # Select positive class (churn = 1) for binary classification
    if shap_values.ndim == 3:
        customer_shap = shap_values[0, :, 1]
    else:
        customer_shap = shap_values[0]

    # Get feature names
    if feature_names is None:
        names = [
            f"Feature_{i}"
            for i in range(len(customer_shap))
        ]
    else:
        names = feature_names

   

    # Convert technical feature names into readable labels
    def clean_feature_name(name):

        # Remove preprocessing prefixes
        name = name.replace("cat__", "").replace("num__", "")

        # Human-readable column names
        column_names = {
            "SeniorCitizen": "Senior Citizen",
            "MonthlyCharges": "Monthly Charges",
            "TotalCharges": "Total Charges",
            "PaymentMethod": "Payment Method",
            "InternetService": "Internet Service",
            "OnlineSecurity": "Online Security",
            "OnlineBackup": "Online Backup",
            "DeviceProtection": "Device Protection",
            "TechSupport": "Tech Support",
            "PhoneService": "Phone Service",
            "MultipleLines": "Multiple Lines",
            "PaperlessBilling": "Paperless Billing",
            "StreamingTV": "Streaming TV",
            "StreamingMovies": "Streaming Movies",
            "Contract": "Contract",
            "Dependents": "Dependents",
            "Partner": "Partner",
            "gender": "Gender",
            "tenure": "Tenure"
        }

        # Separate categorical feature from its category
        if "_" in name:
            column, category = name.split("_", 1)
            column = column_names.get(column, column)
            return f"{column}: {category}"

        return column_names.get(name, name)

    # Build contribution table with clean feature names
    contributions = pd.DataFrame({
        "feature": [clean_feature_name(name) for name in names],
        "shap_value": customer_shap
    })

    # Sort contributions
    contributions = contributions.sort_values(
        by="shap_value",
        ascending=False
    )

    # Positive SHAP values increase churn model output.
    # Negative SHAP values decrease churn model output.
    increasing_risk = contributions[
        contributions["shap_value"] > 0
    ].head(5)

    decreasing_risk = contributions[
        contributions["shap_value"] < 0
    ].sort_values(
        by="shap_value",
        ascending=True
    ).head(5)

    return {
        "churn_prediction": prediction,
        "churn_probability": round(probability, 4),
        "result": "Churn" if prediction == 1 else "No Churn",

        "increasing_churn_factors": [
            {
                "feature": row["feature"],
                "shap_value": round(float(row["shap_value"]), 5)
            }
            for _, row in increasing_risk.iterrows()
        ],

        "decreasing_churn_factors": [
            {
                "feature": row["feature"],
                "shap_value": round(float(row["shap_value"]), 5)
            }
            for _, row in decreasing_risk.iterrows()
        ]
    }

@app.post("/predict-bulk")
async def predict_bulk(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        contents = await file.read()
        customer_df = pd.read_csv(BytesIO(contents))

        required_columns = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "tenure",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "MonthlyCharges",
            "TotalCharges"
        ]

        missing = [
            col for col in required_columns
            if col not in customer_df.columns
        ]

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing}"
            )

        if customer_df.empty:
            raise HTTPException(
                status_code=400,
                detail="The CSV contains no customer records."
            )

        customer_df = customer_df[required_columns].copy()

        numeric_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for col in numeric_columns:
            customer_df[col] = pd.to_numeric(
                customer_df[col],
                errors="coerce"
            )

        if customer_df.isnull().any().any():
            raise HTTPException(
                status_code=400,
                detail="CSV contains missing or invalid values."
            )

        if not customer_df["SeniorCitizen"].isin([0, 1]).all():
            raise HTTPException(
                status_code=400,
                detail="SeniorCitizen must contain only 0 or 1."
            )

        if (
            (customer_df["tenure"] < 0).any()
            or (customer_df["MonthlyCharges"] < 0).any()
            or (customer_df["TotalCharges"] < 0).any()
        ):
            raise HTTPException(
                status_code=400,
                detail="Tenure and charges cannot be negative."
            )

        processed_data = preprocessor.transform(customer_df)

        probabilities = model.predict_proba(
            processed_data
        )[:, 1]

        predictions = model.predict(processed_data)

        results = customer_df.copy()

        results["Churn_Probability"] = probabilities
        results["Churn_Prediction"] = [
            "Yes" if prediction == 1 else "No"
            for prediction in predictions
        ]

        results["Risk_Category"] = [
            "High" if probability >= 0.60
            else "Medium" if probability >= 0.30
            else "Low"
            for probability in probabilities
        ]

        return {
            "total_customers": len(results),
            "predicted_churn": int((predictions == 1).sum()),
            "predicted_no_churn": int((predictions == 0).sum()),
            "results": results.to_dict(orient="records")
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Bulk prediction failed: {str(error)}"
        )
