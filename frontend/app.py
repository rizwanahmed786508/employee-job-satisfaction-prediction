"""
Streamlit frontend for the Employee Job Satisfaction Prediction API.

This app does NOT load the ML model or do any prediction logic itself.
It only collects user input, turns it into a JSON payload, and calls the
FastAPI backend's /predict endpoint. All ML logic (encoding, scaling,
model inference) happens on the backend, exactly as it already does in
main.py.
"""

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Change this if your FastAPI backend runs somewhere else (e.g. a different
# port, or a deployed URL). By default, FastAPI/uvicorn runs on port 8000.
API_URL = "http://backend:8000"

# These must exactly match the Literal values allowed by the Pydantic
# `Employee` model in backend/main.py, otherwise FastAPI will reject the
# request with a 422 validation error.
DEPARTMENTS = ["Admin", "Engineering", "Finance", "HR", "IT", "Operations", "Procurement"]
PROMOTION_OPTIONS = ["yes", "no"]

st.set_page_config(page_title="Employee Job Satisfaction Prediction", layout="centered")

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
page = st.sidebar.radio("Navigate", ["View / About Project", "Predict"])


# ---------------------------------------------------------------------------
# Page 1: View / About Project
# ---------------------------------------------------------------------------
def show_about_page():
    st.title("Employee Job Satisfaction Prediction")

    st.markdown(
        """
        ### Project Overview
        This project predicts an employee's **job satisfaction rating (1–5)**
        based on workplace factors such as department, experience, salary,
        promotion history, manager support, and work-life balance.

        ### What Problem Does It Solve?
        Organizations often struggle to know which employees are at risk of
        low job satisfaction before it leads to disengagement or attrition.
        By feeding in a few basic HR data points, this tool gives an instant,
        data-driven estimate of how satisfied an employee is likely to be —
        helping HR teams prioritize where to intervene.

        ### How the ML Model Works (High Level)
        During training, several classification models (Logistic Regression,
        Decision Tree, Random Forest, KNN, and SVM) were trained on historical
        employee survey data and compared on test accuracy. The
        best-performing model was saved and is the one used by the API for
        predictions.

        ### Input Features Used by the Model
        - **Department** — the employee's department
        - **Experience (Years)** — total years of work experience
        - **Promotion in Last 2 Years** — whether the employee was promoted recently
        - **Age** — the employee's age
        - **Salary (PKR)** — the employee's salary
        - **Manager Support (1–5)** — how supportive the employee's manager is
        - **Work-Life Balance (1–5)** — how balanced the employee's work and personal life is

        ### Prediction Output
        The model outputs a **Satisfaction Rating from 1 to 5**, mapped to a
        human-readable status:

        | Rating | Status              |
        |--------|---------------------|
        | 1      | Very Dissatisfied   |
        | 2      | Dissatisfied        |
        | 3      | Neutral             |
        | 4      | Satisfied           |
        | 5      | Highly Satisfied    |

        ### Technologies Used
        - **Python** — core language
        - **scikit-learn** — model training (Logistic Regression, Decision Tree, Random Forest, KNN, SVM)
        - **FastAPI** — backend API that serves predictions
        - **Streamlit** — this frontend, which only collects input and displays results
        - **Pydantic** — validates incoming request data on the backend

        ### The ML Pipeline (Simplified)
        ```
        User Input
            → Validation (Pydantic, in FastAPI)
            → Encoding (Department & Promotion → numbers)
            → DataFrame Creation
            → Scaling (StandardScaler)
            → ML Model Prediction
            → Satisfaction Rating + Status
        ```
        """
    )


# ---------------------------------------------------------------------------
# Page 2: Predict
# ---------------------------------------------------------------------------
def show_predict_page():
    st.title("Predict Employee Satisfaction")
    st.write("Fill in the employee's details below and click **Predict**.")

    with st.form("predict_form"):
        department = st.selectbox("Department", DEPARTMENTS)
        experience_years = st.number_input(
            "Experience (Years)", min_value=0.1, max_value=50.0, value=1.0, step=0.5
        )
        promotion = st.selectbox("Promotion in Last 2 Years", PROMOTION_OPTIONS)
        age = st.number_input("Age", min_value=18, max_value=119, value=30, step=1)
        salary = st.number_input(
            "Salary (PKR)", min_value=1.0, value=50000.0, step=1000.0
        )
        manager_support = st.slider("Manager Support (1 = Low, 5 = High)", 1, 5, 3)
        work_life_balance = st.slider("Work-Life Balance (1 = Poor, 5 = Excellent)", 1, 5, 3)

        submitted = st.form_submit_button("Predict")

    if submitted:
        # -----------------------------------------------------------------
        # Build the JSON payload. Field names MUST match the Pydantic
        # `Employee` model exactly (department, experience_years, promotion,
        # age, salary, manager_support, work_life_balance).
        # -----------------------------------------------------------------
        payload = {
            "department": department,
            "experience_years": experience_years,
            "promotion": promotion,
            "age": age,
            "salary": salary,
            "manager_support": manager_support,
            "work_life_balance": work_life_balance,
        }

        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        except requests.exceptions.ConnectionError:
            st.error(
                "❌ Could not connect to the backend API. "
                f"Make sure FastAPI is running at {API_URL} "
                "(e.g. `uvicorn main:app --reload` inside the backend/ folder)."
            )
            return
        except requests.exceptions.Timeout:
            st.error("❌ The request to the backend timed out. Please try again.")
            return

        if response.status_code == 200:
            result = response.json()
            rating = result["predicted_rating"]
            status = result["status"]

            st.success("Prediction complete!")
            st.metric(label="Predicted Satisfaction Rating", value=f"{rating} / 5")
            st.write(f"**Employee Status:** {status}")
        else:
            # FastAPI returns 422 for validation errors, with details in the body
            st.error(f"❌ Backend returned an error (status {response.status_code}).")
            try:
                st.json(response.json())
            except ValueError:
                st.write(response.text)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "View / About Project":
    show_about_page()
else:
    show_predict_page()
