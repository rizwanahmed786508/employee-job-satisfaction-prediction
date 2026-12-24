<div align="center">

# 📊 Employee Job Satisfaction Prediction

Predicting a satisfaction rating (1–5) with scikit-learn, FastAPI, Streamlit, Docker and Kubernetes.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-Synthetic-orange)

</div>

> ⚠️ **The dataset is synthetic.** It was simulated for practice. It is **not** real employee data from National Grid Company or any other organization. The scores below are **not** real-world performance, and the model must not be used for HR decisions.

## Overview

A learning project that shows an end-to-end ML workflow on messy data: cleaning, exploration, model comparison, an API, a web form and containers.

```
Streamlit form → FastAPI (validation) → scikit-learn pipeline → rating 1–5
```

## Dataset

File: `dataset/synthetic_employee_satisfaction.csv`

| Item | Value |
|---|---|
| Raw rows | 1,030 |
| Full duplicate rows | 26 |
| Rows after cleaning | 984 |
| Missing values | Department 39, Salary 44, Manager Support 41 |
| Other problems | Mixed department names, ages under 18, negative salaries |
| Features | Department, Age, Experience, Salary (PKR), Work-Life Balance, Manager Support, Promotion |
| Target | `Satisfaction_Rating` (1–5) |

## Method

1. Standardize department names, remove duplicates and invalid rows.
2. Split 80/20, stratified, `random_state=42` (787 train, 197 test).
3. Fill missing values, encode and scale **inside a pipeline**, using training data only.
4. Choose the model by **5-fold cross-validation (macro F1)** on the training data.
5. Report scores on the test set.

## Results (synthetic data)

| Model | CV macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| **Decision Tree (selected)** | **0.890** | **89.85%** | **0.902** |
| Random Forest | 0.851 | 87.82% | 0.882 |
| SVM | 0.726 | 77.16% | 0.774 |
| Logistic Regression | 0.695 | 74.62% | 0.742 |
| KNN | 0.621 | 66.50% | 0.674 |

A baseline that always predicts one class gets 23.86% accuracy.

High tree scores are expected here: the simulated ratings appear to follow simple rules on salary, manager support, work-life balance and promotion. A tree can learn such rules easily. Real survey data is much noisier.

![Model comparison](images/model_comparison.png)

<p>
<img src="images/confusion_matrix.png" width="49%" alt="Confusion matrix" />
<img src="images/feature_importance.png" width="49%" alt="Feature importance" />
</p>

## Data exploration

<p>
<img src="images/missing_values_heatmap.png" width="49%" alt="Missing values" />
<img src="images/feature_correlation_heatmap.png" width="49%" alt="Correlation heatmap" />
<img src="images/satisfaction_distribution.png" width="49%" alt="Satisfaction ratings" />
<img src="images/department_distribution.png" width="49%" alt="Departments" />
<img src="images/salary_distribution.png" width="49%" alt="Salary" />
<img src="images/distribution.png" width="49%" alt="Age" />
</p>

## Project structure

```text
├── src/train.py          # Cleaning, training, model selection, figures
├── backend/              # FastAPI app and Dockerfile
├── frontend/             # Streamlit app and Dockerfile
├── dataset/              # Synthetic CSV
├── notebook/             # Walkthrough that uses src/train.py
├── images/               # Figures made by src/train.py
├── k8s/                  # Minikube manifests
├── tests/                # pytest tests
├── compose.yaml
└── requirements.txt
```

## Run locally

Python 3.12 or 3.13.

```bash
git clone https://github.com/rizwanahmed786508/employee-job-satisfaction-prediction.git
cd employee-job-satisfaction-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py              # creates models/model.joblib
uvicorn main:app --app-dir backend --port 8000
```

In a second terminal (activate `.venv` again):

```bash
# macOS / Linux
API_URL=http://localhost:8000 streamlit run frontend/app.py
# Windows PowerShell
$env:API_URL="http://localhost:8000"; streamlit run frontend/app.py
```

Run tests with `pytest tests`.

## Run with Docker Compose

```bash
docker compose up --build
```

Frontend: http://localhost:8501 · API docs: http://localhost:8000/docs

The model is trained while the backend image is built.

## Run with Minikube

```bash
minikube start
docker compose build
minikube image load employee-satisfaction-api:latest
minikube image load employee-satisfaction-frontend:latest
kubectl apply -f k8s/
minikube service frontend
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | 200 when the model is available |
| `/predict` | POST | Returns `predicted_rating` and `status` |

```json
{"department": "IT", "age": 30, "experience_years": 5, "salary": 90000,
 "work_life_balance": 4, "manager_support": 4, "promotion": "yes"}
```

## Limitations

- Synthetic data, so nothing here says how real employees feel.
- No hyperparameter tuning.
- Uses age and department. A real HR system would need a fairness and privacy review.

## Author

**Rizwan Ahmed** · [GitHub](https://github.com/rizwanahmed786508) · [LinkedIn](https://www.linkedin.com/in/rizwanahmed78) · [Kaggle](https://www.kaggle.com/rizwanahmedlund) · [Email](mailto:rizwanmb310@gmail.com)

## License

See [LICENSE](LICENSE).
