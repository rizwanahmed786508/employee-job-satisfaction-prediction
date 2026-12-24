import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "backend")]

import main  # noqa: E402
import train  # noqa: E402

EMPLOYEE = {"department": "IT", "age": 30, "experience_years": 5,
            "salary": 90000, "work_life_balance": 4, "manager_support": 4,
            "promotion": "yes"}


@pytest.fixture(scope="module")
def client():
    train.train(save_images=False)
    return TestClient(main.app)


def test_cleaning():
    df = train.clean_data(pd.read_csv(train.DATA_PATH))
    assert not df.duplicated().any()
    assert (df["Age"] >= 18).all()
    assert df["Department"].dropna().nunique() == 7


def test_health_and_predict(client):
    assert client.get("/health").status_code == 200
    body = client.post("/predict", json=EMPLOYEE).json()
    assert body["predicted_rating"] in range(1, 6)


@pytest.mark.parametrize("change", [{"age": 10}, {"manager_support": 9},
                                    {"experience_years": 30}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json={**EMPLOYEE, **change}).status_code == 422
