"""FastAPI backend: validates input and returns the predicted rating."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "model.joblib"))

RATINGS = {1: "Very Dissatisfied", 2: "Dissatisfied", 3: "Neutral",
           4: "Satisfied", 5: "Highly Satisfied"}

app = FastAPI(title="Employee Job Satisfaction API (synthetic data demo)")


class Employee(BaseModel):
    department: Literal["Admin", "Engineering", "Finance", "HR", "IT",
                        "Operations", "Procurement"]
    age: Annotated[int, Field(ge=18, le=65)]
    experience_years: Annotated[float, Field(ge=0, le=47)]
    salary: Annotated[float, Field(gt=0, le=1_000_000)]
    work_life_balance: Annotated[int, Field(ge=1, le=5)]
    manager_support: Annotated[int, Field(ge=1, le=5)]
    promotion: Literal["yes", "no"]

    @model_validator(mode="after")
    def experience_fits_age(self):
        if self.experience_years > self.age - 16:
            raise ValueError("experience_years is too high for this age")
        return self


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(503, "Model not found. Run: python src/train.py")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    load_model()
    return {"status": "ok"}


@app.post("/predict")
def predict(employee: Employee):
    row = pd.DataFrame([{
        "Department": employee.department.lower(),
        "Age": employee.age,
        "Experience_Years": employee.experience_years,
        "Salary_PKR": employee.salary,
        "Work_Life_Balance": employee.work_life_balance,
        "Manager_Support": employee.manager_support,
        "Promotion_Last_2Y": 1 if employee.promotion == "yes" else 0,
    }])
    rating = int(load_model().predict(row)[0])
    return {"predicted_rating": rating, "status": RATINGS[rating]}
