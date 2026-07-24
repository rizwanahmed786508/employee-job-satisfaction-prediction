from fastapi import FastAPI
import json
from pydantic import BaseModel, Field
from typing import Annotated, Literal
app = FastAPI()
import pandas as pd
import joblib



class Employee(BaseModel):
    department: Annotated[Literal['Admin','Engineering', 'Finance','HR','IT','Operations','Procurement'], Field(..., description='Department of Employee')]
    experience_years: Annotated[float,  Field(...,gt=0,description='Experience in Years' )]
    promotion: Annotated[Literal['yes','no'], Field(...,description='Promotion in Last two yeas:') ]
    age: Annotated[int, Field(...,gt=0, lt=120,description='Age of the Employee:') ]
    salary: Annotated[float, Field(...,gt=0,description='Salary of the Employee:') ]
    manager_support:  Annotated[float, Field(...,gt=0,lt=6, description='Manager Support for the Employee:') ]
    work_life_balance: Annotated[float, Field(...,gt=0,lt=6, description='Work life balance of the employee of the Employee:') ]



model = joblib.load("backend/employee_satisfaction_model.pkl")
scaler = joblib.load("backend/scaler.pkl")

department_encoder = joblib.load("backend/department_encoder.pkl")
promotion_encoder = joblib.load("backend/promotion_encoder.pkl")

@app.get("/home")
def home():
    return {"Employee Job Satisfication"}

@app.post("/predict")
def predict(employee: Employee):

    # 1. Encode Department
    department = employee.department.lower()
    department = department_encoder.transform([department])[0]

    # 2. Encode Promotion
    promotion = 1 if employee.promotion == "yes" else 0

    # 3. Create DataFrame
    new_data = pd.DataFrame({
        "Department": [department],
        "Age": [employee.age],
        "Experience_Years": [employee.experience_years],
        "Salary_PKR": [employee.salary],
        "Work_Life_Balance": [employee.work_life_balance],
        "Manager_Support": [employee.manager_support],
        "Promotion_Last_2Y": [promotion]
    })

    # 4. Apply scaler
    new_data = scaler.transform(new_data)

    # 5. Prediction
    prediction = model.predict(new_data)[0]

    # 6. Convert rating into meaningful status
    ratings = {
        1: "Very Dissatisfied",
        2: "Dissatisfied",
        3: "Neutral",
        4: "Satisfied",
        5: "Highly Satisfied"
    }

    return {
        "predicted_rating": int(prediction),
        "status": ratings[int(prediction)]
    }

