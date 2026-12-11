# 🛡️ ChurnGuard — Customer Churn Prediction & Intelligence Platform

An end-to-end machine learning platform that predicts customer churn, explains prediction results, and helps businesses identify customers who may be at risk of leaving.

## 🚀 Features

- Customer Churn Prediction: Predict churn probability for individual customers.
- Risk Analytics: Explore customer churn patterns and trends.
- Model Explainability: Understand predictions using SHAP.
- Bulk Prediction: Upload a CSV file to generate predictions for multiple customers.
- REST API: Serve predictions through FastAPI.
- Interactive Dashboard: Explore results through a Streamlit interface.

## 🧠 Machine Learning

Models developed and evaluated:
- Logistic Regression
- Random Forest

Model evaluation and comparison are performed using a held-out test dataset.

SHAP (SHapley Additive exPlanations) is used to interpret the factors influencing model predictions.

## 🛠️ Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- SHAP
- FastAPI and Uvicorn
- Streamlit and Plotly
- Jupyter Notebook

## 📂 Project Structure


churnguard-ml-platform/
├── app/
│   ├── api.py
│   └── dashboard.py
├── data/
├── models/
├── notebooks/
├── src/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md


## ⚙️ Installation

### 1. Clone the repository

bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd churnguard-ml-platform


### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI server

```bash
uvicorn app.api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 5. Start the Streamlit dashboard

Open a second terminal:

```bash
streamlit run app/dashboard.py
```

## 📊 Dataset

This project uses the IBM Telco Customer Churn dataset.

The dataset contains customer information, services, account details, and churn labels.

## 🔍 Explainability

SHAP is used to identify features that increase or decrease the model's predicted churn output.

These explanations help make model predictions more interpretable.

## ⚠️ Disclaimer

This project is intended for educational and demonstration purposes. Predictions are model estimates and should not be treated as definitive customer behavior.

## 👨‍💻 Author

Created as an end-to-end machine learning portfolio project.