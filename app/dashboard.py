

import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd
import requests

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ChurnGuard | Customer Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #111827);
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #26334d;
}

.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(110deg, #172554, #312e81, #164e63);
    border: 1px solid #394b85;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 5px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.metric-card {
    background: #172238;
    border: 1px solid #293955;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 700;
    margin-top: 9px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
    color: #e2e8f0;
}

div[data-testid="stForm"] {
    background: #131e33;
    border: 1px solid #293955;
    padding: 20px;
    border-radius: 15px;
}

.stButton button, 
.stFormSubmitButton button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 45px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border: 1px solid #93c5fd;
    color: white;
}

div[data-testid="stMetric"] {
    background: #172238;
    border: 1px solid #293955;
    padding: 16px;
    border-radius: 13px;
}

hr {
    border-color: #293955;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🛡️ ChurnGuard")
    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Choose a page",
        [
            "🏠 Customer Prediction",
            "📊 Risk Analytics",
            "🧠 Model Explainability",
            "👥 Bulk Prediction"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### System Status")

    try:
        health = requests.get(API_URL, timeout=3)
        api_online = health.status_code == 200
    except requests.exceptions.RequestException:
        api_online = False

    if api_online:
        st.success("Prediction API Online")
    else:
        st.error("Prediction API Offline")

    st.caption("Model: Random Forest")
    st.caption("Environment: Local")

    st.divider()
    st.caption("ChurnGuard v1.0 | ML Intelligence")

# --------------------------------------------------
    # HEADER
    # --------------------------------------------------
    # SIDEBAR code ends above


if selected_page == "👥 Bulk Prediction":

  
    st.markdown("""
    <div class="hero">
        <h1>👥 Bulk Customer Prediction</h1>
        <p>Analyze multiple customers and identify churn risks.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📁 Upload Customer Dataset")

    required_columns = [
        "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges"
    ]

    template = pd.DataFrame(columns=required_columns)

    st.download_button(
        "⬇️ Download CSV Template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="churnguard_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV file",
        type=["csv"],
        key="bulk_csv"
    )

    if uploaded_file is not None:

        try:
            customer_df = pd.read_csv(uploaded_file)

            missing = [
                col for col in required_columns
                if col not in customer_df.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")

            elif customer_df.empty:
                st.error("The uploaded file is empty.")

            else:
                st.success(
                    f"{len(customer_df)} customer records loaded."
                )

                st.subheader("Dataset Preview")
                st.dataframe(
                    customer_df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "🚀 Analyze All Customers",
                    use_container_width=True,
                    key="run_bulk"
                ):

                    with st.spinner("Analyzing customers..."):

                        try:
                            response = requests.post(
                                f"{API_URL}/predict-bulk",
                                files={
                                    "file": (
                                        uploaded_file.name,
                                        uploaded_file.getvalue(),
                                        "text/csv"
                                    )
                                },
                                timeout=180
                            )

                            response.raise_for_status()
                            result = response.json()

                            st.session_state["bulk_results"] = pd.DataFrame(
                                result["results"]
                            )

                        except requests.exceptions.RequestException as error:
                            detail = (
                                error.response.text
                                if error.response is not None
                                else str(error)
                            )
                            st.error(f"Prediction API error: {detail}")

        except Exception as error:
            st.error(f"Could not read CSV: {error}")

    if "bulk_results" in st.session_state:

        results_df = st.session_state["bulk_results"]

        st.divider()
        st.subheader("📊 Customer Churn Intelligence")

        total = len(results_df)

        churn_count = (
            results_df["Churn_Prediction"] == "Yes"
        ).sum()

        no_churn_count = total - churn_count

        high = (results_df["Risk_Category"] == "High").sum()
        medium = (results_df["Risk_Category"] == "Medium").sum()
        low = (results_df["Risk_Category"] == "Low").sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", total)
        c2.metric("Predicted Churn", int(churn_count))
        c3.metric("No Churn", int(no_churn_count))
        c4.metric("High Risk", int(high))

        st.subheader("Risk Distribution")

        risk_df = pd.DataFrame({
            "Risk Category": ["High", "Medium", "Low"],
            "Customers": [int(high), int(medium), int(low)]
        })

        st.bar_chart(
            risk_df.set_index("Risk Category")
        )

        st.subheader("Prediction Results")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Prediction Report",
            results_df.to_csv(index=False).encode("utf-8"),
            file_name="churnguard_bulk_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

elif selected_page == "📊 Risk Analytics":

    st.markdown("""
    <div class="hero">
        <h1>📊 ChurnGuard Risk Analytics</h1>
        <p>Customer retention, churn patterns and business intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    from pathlib import Path
    import plotly.express as px

    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    df = pd.read_csv(data_path)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    df = df.dropna(subset=["TotalCharges"])

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()
    churn_rate = churned / total_customers * 100
    avg_charges = df["MonthlyCharges"].mean()

    st.markdown("### 📌 Business Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Average Monthly Charges", f"${avg_charges:.2f}")

    st.divider()

    # CHURN DISTRIBUTION

    st.markdown("### 📈 Customer Churn Distribution")

    left, right = st.columns(2)

    with left:

        churn_df = pd.DataFrame({
            "Customer Status": ["Churned", "Retained"],
            "Customers": [churned, retained]
        })

        fig = px.pie(
            churn_df,
            names="Customer Status",
            values="Customers",
            hole=0.55,
            title="Churn vs Retained Customers"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    # CONTRACT ANALYSIS

    with right:

        contract_df = (
            df.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            contract_df,
            x="Contract",
            y="Churn Rate",
            color="Contract",
            title="Churn Rate by Contract Type",
            text_auto=".1f"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # TENURE ANALYSIS

    st.markdown("### 👥 Customer Tenure Analysis")

    df["Tenure Group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0–12 Months",
            "13–24 Months",
            "25–48 Months",
            "49–72 Months"
        ]
    )

    tenure_df = (
        df.groupby("Tenure Group", observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        tenure_df,
        x="Tenure Group",
        y="Churn Rate",
        color="Churn Rate",
        title="Churn Rate Across Customer Tenure",
        text_auto=".1f"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # MONTHLY CHARGES

    st.markdown("### 💰 Monthly Charges Analysis")

    fig = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        barmode="overlay",
        opacity=0.75,
        nbins=30,
        title="Monthly Charges by Churn Status"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Analytics calculated from the IBM Telco Customer Churn dataset. "
        "These are descriptive insights, not causal conclusions."
    )
elif selected_page == "🧠 Model Explainability":



    st.title("🧠 Model Explainability")
    st.markdown("Understand which customer factors influence churn predictions.")

    prediction = st.session_state.get("prediction")

    if prediction is None:
        st.info("Make a customer prediction first. Its SHAP explanation will appear here.")
    else:
        increasing = prediction.get("increasing_churn_factors", [])
        decreasing = prediction.get("decreasing_churn_factors", [])

        shap_col1, shap_col2 = st.columns(2)

        with shap_col1:
            st.subheader("🔴 Increasing Churn Risk")

            if increasing:
                for item in increasing:
                    feature = item["feature"]
                    value = item["shap_value"]

                    st.write(f"**{feature}**")
                    st.progress(min(abs(value) / 0.2, 1.0))
                    st.caption(f"SHAP contribution: +{value:.5f}")
            else:
                st.info("No positive SHAP contributions found.")

        with shap_col2:
            st.subheader("🟢 Reducing Churn Risk")

            if decreasing:
                for item in decreasing:
                    feature = item["feature"]
                    value = item["shap_value"]

                    st.write(f"**{feature}**")
                    st.progress(min(abs(value) / 0.2, 1.0))
                    st.caption(f"SHAP contribution: {value:.5f}")
            else:
                st.info("No negative SHAP contributions found.")

else:
    # KEEP YOUR EXISTING CUSTOMER PREDICTION CODE HERE


    # Your existing Customer Prediction dashboard

   
    st.markdown("""
        ...
    """)

    # ALL YOUR EXISTING DASHBOARD CODE
    # Until the final line of the file

    st.markdown("""
    <div class="hero">
        <h1>Customer Intelligence Dashboard</h1>
        <p>
            Predict customer churn, evaluate risk and transform
            machine learning predictions into actionable insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------
    # CUSTOMER INPUT FORM
    # --------------------------------------------------

    st.markdown(
        '<div class="section-title">👤 Customer Profile</div>',
        unsafe_allow_html=True
    )

    with st.form("customer_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Personal Information")

            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", 0, 100, 12
            )

        with col2:
            st.markdown("#### Services")

            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )
            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )
            tech = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        with col3:
            st.markdown("#### Billing & Subscription")

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges", min_value=0.0, value=70.0
            )
            total = st.number_input(
                "Total Charges", min_value=0.0, value=840.0
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🚀  Analyze Customer Churn Risk",
            use_container_width=True
        )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if submitted:

        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }

        try:
            with st.spinner("Analyzing customer profile..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=customer_data,
                    timeout=120
                )

                response.raise_for_status()

                st.session_state["prediction"] = response.json()
                st.session_state["customer"] = customer_data

        except requests.exceptions.RequestException as error:
            st.error(f"Prediction service error: {error}")

    # --------------------------------------------------
    # RESULTS DASHBOARD
    # --------------------------------------------------

    if "prediction" in st.session_state:

        result = st.session_state["prediction"]
        customer = st.session_state["customer"]

        probability = result["churn_probability"]
        prediction = result["churn_prediction"]

        # Product display bands; configurable business thresholds
        if probability < 0.30:
            risk = "Low"
            risk_color = "#22c55e"
        elif probability < 0.60:
            risk = "Medium"
            risk_color = "#f59e0b"
        else:
            risk = "High"
            risk_color = "#ef4444"

        st.divider()

        st.markdown(
            '<div class="section-title">📊 Prediction Intelligence</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)

        with m1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with m2:
            st.metric(
                "Customer Risk",
                risk
            )

        with m3:
            st.metric(
                "Model Prediction",
                result["result"]
            )

        left, right = st.columns([1.15, 1])

        with left:

            st.markdown("### Churn Risk Indicator")

            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"color": "white"}},
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "white"
                    },
                    "bar": {"color": risk_color},
                    "bgcolor": "#172238",
                    "bordercolor": "#334155",
                    "steps": [
                        {"range": [0, 30], "color": "#14532d"},
                        {"range": [30, 60], "color": "#78350f"},
                        {"range": [60, 100], "color": "#7f1d1d"}
                    ]
                }
            ))

            gauge.update_layout(
                height=300,
                margin=dict(l=25, r=25, t=35, b=20),
                paper_bgcolor="#0b1020",
                font={"color": "white"}
            )

            st.plotly_chart(gauge, use_container_width=True)

        with right:

            st.markdown("### Risk Assessment")

            st.markdown(
                f"""
                <div style="
                    background:#172238;
                    border:1px solid #293955;
                    border-radius:15px;
                    padding:25px;
                    margin-top:10px;
                ">
                    <div style="color:#94a3b8;">
                        CUSTOMER RISK CATEGORY
                    </div>
                    <h1 style="color:{risk_color};">
                        {risk.upper()} RISK
                    </h1>
                    <p style="color:#cbd5e1;">
                        Model prediction: {result["result"]}
                    </p>
                    <hr style="border-color:#334155;">
                    <p style="color:#94a3b8;">
                        Contract: {customer["Contract"]}
                    </p>
                    <p style="color:#94a3b8;">
                        Tenure: {customer["tenure"]} months
                    </p>
                    <p style="color:#94a3b8;">
                        Monthly Charges: ${customer["MonthlyCharges"]:.2f}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            "Risk bands are initial display thresholds, not calibrated "
            "business decisions. Validate them before operational use."
        )

        st.markdown("### Customer Profile Summary")

        p1, p2, p3, p4 = st.columns(4)

        p1.metric("Contract", customer["Contract"])
        p2.metric("Tenure", f'{customer["tenure"]} months')
        p3.metric("Internet", customer["InternetService"])
        p4.metric("Monthly Bill", f'${customer["MonthlyCharges"]:.2f}')

        
        # --------------------------------------------------
        # SHAP EXPLANATIONS
        # --------------------------------------------------

        st.divider()
        st.subheader("🧠 Why Did the Model Make This Prediction?")

        increasing = result.get("increasing_churn_factors", [])
        decreasing = result.get("decreasing_churn_factors", [])

        shap_col1, shap_col2 = st.columns(2)

        with shap_col1:
            st.markdown("### 🔴 Increasing Churn Risk")

            if increasing:
                for item in increasing:
                    feature = item["feature"]
                    value = item["shap_value"]

                    st.write(f"**{feature}**")
                    st.progress(min(abs(value) / 0.2, 1.0))
                    st.caption(f"SHAP contribution: +{value:.5f}")
            else:
                st.info("No positive SHAP contributions found.")

        with shap_col2:
            st.markdown("### 🟢 Reducing Churn Risk")

            if decreasing:
                for item in decreasing:
                    feature = item["feature"]
                    value = item["shap_value"]

                    st.write(f"**{feature}**")
                    st.progress(min(abs(value) / 0.2, 1.0))
                    st.caption(f"SHAP contribution: {value:.5f}")
            else:
                st.info("No negative SHAP contributions found.")

        st.caption(
            "SHAP values explain contributions to the model output. "
            "They do not establish causation."
        )


    else:

        st.info(
            "Enter customer details above and click Analyze Customer "
            "Churn Risk to generate your first intelligence report."
        )
