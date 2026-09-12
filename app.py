
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Attrition Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

    /* Main background */
    .stApp {
        background: #07111f;
        color: #ffffff;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #08172b;
        border-right: 1px solid #172d4d;
    }

    section[data-testid="stSidebar"] * {
        color: #dce8f7;
    }

    /* Main content */
    .block-container {
        padding-top: 2rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1500px;
    }

    /* Headings */
    h1 {
        color: #ffffff !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }

    h2, h3 {
        color: #ffffff !important;
    }

    /* KPI cards */
    .metric-card {
        background: linear-gradient(145deg, #0d2340, #0a1b32);
        border: 1px solid #173b64;
        border-radius: 16px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.20);
    }

    .metric-title {
        color: #8da8c7;
        font-size: 14px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 30px;
        font-weight: 700;
    }

    .metric-subtitle {
        color: #5ca9ff;
        font-size: 12px;
        margin-top: 8px;
    }

    /* Section cards */
    .dashboard-card {
        background: #0a1b32;
        border: 1px solid #173b64;
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 20px;
    }

    /* Small text */
    .muted {
        color: #8da8c7;
        font-size: 14px;
    }

    /* Hide Streamlit menu/footer */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD PROJECT FILES
# ==========================================

model = joblib.load("attrition_logistic_model.pkl")
scaler = joblib.load("attrition_scaler.pkl")
feature_names = joblib.load("attrition_features.pkl")

employee_data = pd.read_csv(
    "employee_attrition_risk_results.csv"
)

# ==========================================

# ==========================================
# SIDEBAR & NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown("## 📊 ATTRITION")
    st.markdown("### INTELLIGENCE")
    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    st.markdown("**NAVIGATION**")

    page = st.radio(
        "",
        [
            "🏠 Overview",
            "👤 Employee Risk",
            "🏢 Department Analysis",
            "🔍 Risk Drivers"
        ]
    )

    st.markdown("---")
    st.markdown(
        '<p class="muted">AI-powered workforce risk analytics</p>',
        unsafe_allow_html=True
    )


# ==========================================
# HEADER
# ==========================================

st.markdown("# Employee Attrition Intelligence")

st.markdown(
    '<p class="muted">Machine Learning–Based Workforce Risk & Early Warning System</p>',
    unsafe_allow_html=True
)

st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)


# ==========================================
# COMMON METRICS
# ==========================================

total_employees = len(employee_data)

high_risk = (employee_data["Risk Category"] == "High").sum()
medium_risk = (employee_data["Risk Category"] == "Medium").sum()
low_risk = (employee_data["Risk Category"] == "Low").sum()

avg_risk = employee_data["Risk Score (%)"].mean()

actual_attrition = employee_data["Attrition"].sum()
attrition_rate = employee_data["Attrition"].mean() * 100


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "🏠 Overview":

    st.markdown("### Workforce Overview")

    col1, col2, col3, col4, col5 = st.columns(5)

    cards = [
        ("Total Employees", f"{total_employees:,}", "Workforce analysed"),
        ("High Risk", f"{high_risk:,}", "Immediate attention"),
        ("Medium Risk", f"{medium_risk:,}", "Monitor closely"),
        ("Low Risk", f"{low_risk:,}", "Lower risk"),
        ("Average Risk", f"{avg_risk:.1f}%", "Model-estimated")
    ]

    for col, (title, value, subtitle) in zip(
        [col1, col2, col3, col4, col5],
        cards
    ):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-subtitle">{subtitle}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### Risk Distribution")

        risk_distribution = (
            employee_data["Risk Category"]
            .value_counts()
            .reindex(["Low", "Medium", "High"])
            .fillna(0)
        )

        st.bar_chart(risk_distribution, height=260)

    with chart_col2:
        st.markdown("### Attrition Overview")

        attrition_data = pd.DataFrame({
            "Status": ["Stayed", "Left"],
            "Employees": [
                total_employees - actual_attrition,
                actual_attrition
            ]
        })

        st.bar_chart(
            attrition_data.set_index("Status"),
            height=260
        )

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    st.markdown("### 📌 Executive Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric(
            "Actual Attrition Rate",
            f"{attrition_rate:.1f}%"
        )

    with summary_col2:
        st.metric(
            "High-Risk Workforce",
            f"{high_risk / total_employees * 100:.1f}%"
        )

    with summary_col3:
        st.metric(
            "Employees at Medium/High Risk",
            f"{(medium_risk + high_risk):,}"
        )


# ==========================================
# EMPLOYEE RISK PAGE
# ==========================================

elif page == "👤 Employee Risk":

    st.markdown("## 👤 Individual Employee Risk Profile")

    employee_options = employee_data.index.tolist()

    selected_employee_id = st.selectbox(
        "Select Employee",
        employee_options
    )

    selected_employee = employee_data.loc[selected_employee_id]

    risk_score = selected_employee["Risk Score (%)"]
    risk_category = selected_employee["Risk Category"]

    if risk_category == "High":
        risk_color = "#ef4444"
    elif risk_category == "Medium":
        risk_color = "#f59e0b"
    else:
        risk_color = "#22c55e"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Risk Score", f"{risk_score:.1f}%")

    with col2:
        st.metric("Risk Category", risk_category)

    with col3:
        st.metric("Job Role", selected_employee["JobRole"])

    with col4:
        st.metric("Department", selected_employee["Department"])

    st.markdown("### Employee Details")

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:
        st.write(f"**Age:** {selected_employee['Age']}")
        st.write(f"**Monthly Income:** ₹{selected_employee['MonthlyIncome']:,.0f}")
        st.write(f"**Job Level:** {selected_employee['JobLevel']}")
        st.write(f"**Overtime:** {selected_employee['OverTime']}")

    with detail_col2:
        st.write(f"**Job Satisfaction:** {selected_employee['JobSatisfaction']}/4")
        st.write(f"**Job Involvement:** {selected_employee['JobInvolvement']}/4")
        st.write(f"**Years at Company:** {selected_employee['YearsAtCompany']}")
        st.write(f"**Years with Manager:** {selected_employee['YearsWithCurrManager']}")

    st.markdown("### Risk Level")

    st.progress(min(int(risk_score), 100))

    st.markdown(
        f"""
        <div style="
            padding:15px;
            border-radius:10px;
            background-color:{risk_color}22;
            border-left:5px solid {risk_color};
            margin-bottom:20px;
        ">
            <b style="color:{risk_color}; font-size:20px;">
                {risk_category} Risk — {risk_score:.1f}%
            </b>
            <br>
            <span style="color:#b8c7d9;">
                Model-estimated attrition risk based on available employee attributes.
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------
    # Individual Risk Factors
    # -------------------------------

    st.markdown("### ⚠️ Key Risk Factors")

    employee_features = selected_employee.drop(
        labels=["Attrition", "Risk Score (%)", "Risk Category"],
        errors="ignore"
    )

    employee_df = pd.DataFrame([employee_features])

    employee_encoded = pd.get_dummies(
        employee_df,
        columns=employee_df.select_dtypes(include=["object"]).columns,
        drop_first=True
    )

    employee_encoded = employee_encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    employee_scaled = scaler.transform(employee_encoded)

    contributions = employee_scaled[0] * model.coef_[0]

    risk_factors = pd.DataFrame({
        "Feature": feature_names,
        "Contribution": contributions
    })

    risk_factors = (
        risk_factors
        .sort_values("Contribution", ascending=False)
        .head(5)
    )

    risk_factors["Feature"] = risk_factors["Feature"].replace({
        "OverTime_Yes": "Overtime",
        "JobRole_Research Scientist": "Research Scientist Role",
        "JobRole_Laboratory Technician": "Laboratory Technician Role",
        "BusinessTravel_Travel_Frequently": "Frequent Business Travel",
        "BusinessTravel_Travel_Rarely": "Rare Business Travel",
        "IncomePerYearExperience": "Income Relative to Experience",
        "YearsWithCurrManager": "Years with Current Manager",
        "NumCompaniesWorked": "Number of Companies Worked",
        "JobLevel": "Job Level",
        "MonthlyIncome": "Monthly Income"
    })

    st.dataframe(
        risk_factors.rename(
            columns={"Contribution": "Risk Contribution"}
        ).round(3),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Positive contributions push the model toward higher predicted attrition risk. "
        "These relationships do not establish causation."
    )

    # -------------------------------
    # What-If Simulator
    # -------------------------------

    st.markdown("---")
    st.markdown("## 🧪 What-If Risk Simulator")

    st.caption(
        "Adjust selected factors to explore how the model-estimated risk changes."
    )

    sim_col1, sim_col2 = st.columns(2)

    with sim_col1:
        sim_overtime = st.selectbox(
            "Overtime",
            ["No", "Yes"],
            index=0 if selected_employee["OverTime"] == "No" else 1
        )

        sim_job_satisfaction = st.slider(
            "Job Satisfaction",
            1, 4,
            int(selected_employee["JobSatisfaction"])
        )

    with sim_col2:
        sim_job_involvement = st.slider(
            "Job Involvement",
            1, 4,
            int(selected_employee["JobInvolvement"])
        )

        sim_worklife = st.slider(
            "Work-Life Balance",
            1, 4,
            int(selected_employee["WorkLifeBalance"])
        )

    sim_employee = selected_employee.drop(
        labels=["Attrition", "Risk Score (%)", "Risk Category"],
        errors="ignore"
    ).copy()

    sim_employee["OverTime"] = sim_overtime
    sim_employee["JobSatisfaction"] = sim_job_satisfaction
    sim_employee["JobInvolvement"] = sim_job_involvement
    sim_employee["WorkLifeBalance"] = sim_worklife

    sim_employee["EngagementScore"] = (
        sim_employee["JobInvolvement"]
        + sim_employee["JobSatisfaction"]
        + sim_employee["EnvironmentSatisfaction"]
    ) / 3

    sim_employee["WorkloadStress"] = (
        (sim_employee["OverTime"] == "Yes")
        & (sim_employee["JobInvolvement"] <= 2)
    ).astype(int)

    sim_employee["IncomePerYearExperience"] = (
        sim_employee["MonthlyIncome"]
        / (sim_employee["TotalWorkingYears"] + 1)
    )

    sim_employee["PromotionDelay"] = (
        sim_employee["YearsSinceLastPromotion"] >= 5
    ).astype(int)

    sim_df = pd.DataFrame([sim_employee])

    sim_encoded = pd.get_dummies(
        sim_df,
        columns=sim_df.select_dtypes(include=["object"]).columns,
        drop_first=True
    )

    sim_encoded = sim_encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    sim_scaled = scaler.transform(sim_encoded)

    sim_probability = model.predict_proba(sim_scaled)[0, 1]
    sim_risk_score = sim_probability * 100

    if sim_probability < 0.30:
        sim_category = "Low"
    elif sim_probability <= 0.60:
        sim_category = "Medium"
    else:
        sim_category = "High"

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Simulated Risk Score",
            f"{sim_risk_score:.1f}%"
        )

    with result_col2:
        st.metric(
            "Simulated Risk Category",
            sim_category
        )

    st.progress(min(int(sim_risk_score), 100))


# ==========================================
# DEPARTMENT ANALYSIS PAGE
# ==========================================

elif page == "🏢 Department Analysis":

    st.markdown("## 🏢 Department Risk Analysis")

    department_risk = (
        employee_data
        .groupby("Department")["Risk Score (%)"]
        .mean()
        .sort_values(ascending=False)
    )

    st.markdown("### Average Model-Estimated Risk by Department")

    st.bar_chart(department_risk)

    st.markdown("### Department Summary")

    department_summary = (
        employee_data
        .groupby("Department")
        .agg(
            Employees=("Department", "size"),
            Average_Risk=("Risk Score (%)", "mean"),
            High_Risk=("Risk Category", lambda x: (x == "High").sum()),
            Actual_Attrition=("Attrition", "sum")
        )
        .sort_values("Average_Risk", ascending=False)
    )

    department_summary["Average_Risk"] = (
        department_summary["Average_Risk"].round(1)
    )

    st.dataframe(
        department_summary,
        use_container_width=True
    )


# ==========================================
# RISK DRIVERS PAGE
# ==========================================

elif page == "🔍 Risk Drivers":

    st.markdown("## 🔍 Top Attrition Risk Drivers")

    coefficients = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": model.coef_[0]
    })

    coefficients["Importance"] = coefficients["Coefficient"].abs()

    top_drivers = (
        coefficients
        .sort_values("Importance", ascending=False)
        .head(10)
        .sort_values("Coefficient")
    )

    driver_names = {
        "OverTime_Yes": "Overtime",
        "BusinessTravel_Travel_Frequently": "Frequent Business Travel",
        "BusinessTravel_Travel_Rarely": "Rare Business Travel",
        "JobRole_Laboratory Technician": "Laboratory Technician Role",
        "JobRole_Sales Representative": "Sales Representative Role",
        "JobRole_Sales Executive": "Sales Executive Role",
        "JobLevel": "Job Level",
        "NumCompaniesWorked": "Number of Companies Worked",
        "MonthlyIncome": "Monthly Income",
        "YearsWithCurrManager": "Years with Current Manager",
        "MaritalStatus_Single": "Single Marital Status"
    }

    top_drivers["Feature"] = top_drivers["Feature"].replace(driver_names)

    st.dataframe(
        top_drivers[["Feature", "Coefficient"]].round(3),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Positive coefficients indicate an association with higher model-estimated "
        "attrition risk; negative coefficients indicate lower predicted risk. "
        "These relationships should not be interpreted as causation."
    )
