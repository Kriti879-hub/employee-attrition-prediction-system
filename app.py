import streamlit as st
import joblib
import pandas as pd
import numpy as np

# -------------------------
# Page Settings
# -------------------------
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Employee Attrition Prediction System")
st.write("Fill the employee details below and click Predict.")

# -------------------------
# Load Model
# -------------------------
model = joblib.load("employee_attrition_model.pkl")
scaler = joblib.load("scaler.pkl")

st.success("✅ Model Loaded Successfully")

st.markdown("---")
st.header("Employee Details")
# -------------------------
# Employee Information
# -------------------------

age = st.number_input("Age", 18, 60, 30)

business_travel = st.selectbox(
    "Business Travel",
    [
        "Non-Travel",
        "Travel_Frequently",
        "Travel_Rarely"
    ]
)

daily_rate = st.number_input(
    "Daily Rate",
    min_value=100,
    max_value=1500,
    value=800
)

department = st.selectbox(
    "Department",
    [
        "Human Resources",
        "Research & Development",
        "Sales"
    ]
)

distance_from_home = st.number_input(
    "Distance From Home",
    1,
    30,
    5
)

education = st.selectbox(
    "Education",
    [1,2,3,4,5]
)

education_field = st.selectbox(
    "Education Field",
    [
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree"
    ]
)

environment_satisfaction = st.selectbox(
    "Environment Satisfaction",
    [1,2,3,4]
)

gender = st.selectbox(
    "Gender",
    [
        "Female",
        "Male"
    ]
)

hourly_rate = st.number_input(
    "Hourly Rate",
    30,
    100,
    65
)

job_involvement = st.selectbox(
    "Job Involvement",
    [1,2,3,4]
)

job_level = st.selectbox(
    "Job Level",
    [1,2,3,4,5]
)

job_role = st.selectbox(
    "Job Role",
    [
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative"
    ]
)

job_satisfaction = st.selectbox(
    "Job Satisfaction",
    [1,2,3,4]
)

marital_status = st.selectbox(
    "Marital Status",
    [
        "Divorced",
        "Married",
        "Single"
    ]
)
# -------------------------
# Remaining Employee Details
# -------------------------

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=50000,
    value=10000
)

monthly_rate = st.number_input(
    "Monthly Rate",
    min_value=1000,
    max_value=30000,
    value=15000
)

num_companies_worked = st.number_input(
    "Number of Companies Worked",
    min_value=0,
    max_value=10,
    value=2
)

overtime = st.selectbox(
    "Over Time",
    [
        "No",
        "Yes"
    ]
)

percent_salary_hike = st.number_input(
    "Percent Salary Hike",
    min_value=10,
    max_value=30,
    value=15
)

performance_rating = st.selectbox(
    "Performance Rating",
    [1, 2, 3, 4]
)

relationship_satisfaction = st.selectbox(
    "Relationship Satisfaction",
    [1, 2, 3, 4]
)

stock_option_level = st.selectbox(
    "Stock Option Level",
    [0, 1, 2, 3]
)

total_working_years = st.number_input(
    "Total Working Years",
    min_value=0,
    max_value=40,
    value=10
)

training_times_last_year = st.number_input(
    "Training Times Last Year",
    min_value=0,
    max_value=10,
    value=2
)

work_life_balance = st.selectbox(
    "Work Life Balance",
    [1, 2, 3, 4]
)

years_at_company = st.number_input(
    "Years At Company",
    min_value=0,
    max_value=40,
    value=5
)

years_in_current_role = st.number_input(
    "Years In Current Role",
    min_value=0,
    max_value=20,
    value=3
)

years_since_last_promotion = st.number_input(
    "Years Since Last Promotion",
    min_value=0,
    max_value=15,
    value=1
)

years_with_curr_manager = st.number_input(
    "Years With Current Manager",
    min_value=0,
    max_value=20,
    value=3
)

st.markdown("---")

predict = st.button("🔍 Predict")
# -------------------------
# Prediction Logic
# -------------------------

if predict:

    # categorical mapping (same as training encoding)
    def encode_input():

        input_data = np.array([[
            age,
            0 if business_travel == "Non-Travel" else (1 if business_travel == "Travel_Frequently" else 2),
            daily_rate,
            0 if department == "Human Resources" else (1 if department == "Research & Development" else 2),
            distance_from_home,
            education,
            0 if education_field == "Human Resources" else
            1 if education_field == "Life Sciences" else
            2 if education_field == "Marketing" else
            3 if education_field == "Medical" else
            4 if education_field == "Other" else 5,
            environment_satisfaction,
            0 if gender == "Female" else 1,
            hourly_rate,
            job_involvement,
            job_level,
            0 if job_role == "Healthcare Representative" else
            1 if job_role == "Human Resources" else
            2 if job_role == "Laboratory Technician" else
            3 if job_role == "Manager" else
            4 if job_role == "Manufacturing Director" else
            5 if job_role == "Research Director" else
            6 if job_role == "Research Scientist" else
            7 if job_role == "Sales Executive" else 8,
            job_satisfaction,
            0 if marital_status == "Divorced" else
            1 if marital_status == "Married" else 2,
            monthly_income,
            monthly_rate,
            num_companies_worked,
            0 if overtime == "No" else 1,
            percent_salary_hike,
            performance_rating,
            relationship_satisfaction,
            stock_option_level,
            total_working_years,
            training_times_last_year,
            work_life_balance,
            years_at_company,
            years_in_current_role,
            years_since_last_promotion,
            years_with_curr_manager
        ]])

        return input_data

    input_data = encode_input()

    # scale input
    input_data = scaler.transform(input_data)

    # prediction
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    # output
    st.markdown("## 🎯 Prediction Result")

    if prediction[0] == 1:
        st.error("❌ Employee is Likely to LEAVE the Company")
    else:
        st.success("✅ Employee is Likely to STAY")

    st.info(f"📊 Probability of Leaving: {round(probability * 100, 2)} %")