# Machine Learning-Based Employee Attrition Prediction and Risk Scoring System

## Project Overview

This project develops a machine learning-based system for predicting employee attrition and assigning an individual risk score to employees.

The system is designed as an early-warning decision-support tool to help organizations identify employees who may be at higher risk of leaving and understand factors associated with attrition.

## Objectives

- Predict the probability of employee attrition.
- Generate an individual employee risk score.
- Categorize employees into Low, Medium, and High risk.
- Identify important factors associated with attrition.
- Provide department-level risk analysis.
- Provide an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Machine Learning

## Machine Learning Models

The following models were evaluated:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

Logistic Regression was selected as the final model because it provided the highest recall for employees who left, which is important for an early-warning attrition system.

## Final Model Performance

- Accuracy: 76.87%
- Precision: 37.04%
- Recall: 63.83%
- F1 Score: 46.88%
- ROC-AUC: 80.19%

## Feature Engineering

Additional features created:

- Income Per Year Experience
- Promotion Delay
- Engagement Score
- Workload Stress

## Risk Classification

The predicted attrition probability is converted into a percentage-based risk score.

- Low Risk: below 30%
- Medium Risk: 30% to 60%
- High Risk: above 60%

## Dashboard

The Streamlit dashboard contains:

- Overview
- Employee Risk
- Department Analysis
- Risk Drivers
- Individual employee risk profiles
- What-if risk simulation

## Project Structure

```text
Employee_Attrition_Project/
├── app.py
├── employee_attrition_risk_results.csv
├── attrition_logistic_model.pkl
├── attrition_scaler.pkl
├── attrition_features.pkl
├── Palo Alto Networks.csv
├── requirements.txt
└── README.md
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit dashboard:

```bash
streamlit run app.py
```

## Note

The model provides statistical predictions and decision-support information. A risk score should not be treated as proof that an individual employee will leave.

##
```bash
website link -> https://employee-attritionn.streamlit.app/
```
