<div align="center">

# 📊 Employee Job Satisfaction Prediction using Machine Learning

### Predicting employee satisfaction levels from workplace and demographic data using a complete end-to-end ML pipeline

<br>

[![Python](https://img.shields.io/badge/Python-3.14.4-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge&logo=plotly&logoColor=white)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-3776AB?style=for-the-badge)](https://seaborn.pydata.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-blueviolet?style=for-the-badge)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-Images-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com/r/rizwanahmeddev/employee-satisfaction-api)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Minikube-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](https://minikube.sigs.k8s.io/docs/)
[![Data Cleaning](https://img.shields.io/badge/Data-Cleaning-2E8B57?style=for-the-badge)](#)
[![EDA](https://img.shields.io/badge/EDA-Exploratory%20Analysis-0EA5E9?style=for-the-badge)](#)
[![Open Source](https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge)](#)
[![GitHub Stars](https://img.shields.io/github/stars/rizwanahmed786508/Employee-Job-Satisfaction-Prediction?style=for-the-badge&color=yellow)](https://github.com/rizwanahmed786508)
[![Last Commit](https://img.shields.io/github/last-commit/rizwanahmed786508/Employee-Job-Satisfaction-Prediction?style=for-the-badge)](https://github.com/rizwanahmed786508/Employee-Job-Satisfaction-Prediction)
[![Repo Size](https://img.shields.io/badge/Repo%20Size-Lightweight-blue?style=for-the-badge)](#)

</div>

<br>

<div align="center">

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│     EMPLOYEE JOB SATISFACTION PREDICTION USING MACHINE LEARNING  │
│                                                                  │
│     Data Cleaning • EDA • Feature Engineering • Model Comparison │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

</div>

---

## 📖 Project Overview

Employee satisfaction is one of the most important indicators of organizational health. Dissatisfied employees are more likely to disengage, underperform, or leave the organization, while satisfied employees tend to be more productive and loyal. Understanding what drives satisfaction — and being able to predict it — gives HR teams a powerful tool for proactive decision-making rather than reactive damage control.

This project builds a complete Machine Learning pipeline that predicts an employee's **Job Satisfaction Rating (1–5)** using workplace and demographic factors such as department, age, experience, salary, work-life balance, manager support, and promotion history. The dataset was intentionally designed to reflect real-world conditions — containing missing values, duplicate records, and inconsistent entries — so the project also demonstrates how to take messy, unstructured data and transform it into a clean, model-ready dataset.

Multiple classification models were trained and compared to identify the most effective approach for this problem, and the best-performing model was used to generate predictions. This mirrors how such a system could realistically be used inside an HR analytics tool — helping organizations monitor satisfaction trends, flag at-risk employees, and make data-driven workforce decisions.

---

## 🎯 Objectives

- 📂 Prepare a realistic employee survey dataset
- 🧪 Simulate real-world dirty data conditions
- 🧹 Perform thorough data cleaning
- 📊 Conduct exploratory data analysis (EDA)
- 🔢 Engineer features suitable for machine learning
- 🤖 Build multiple machine learning models
- ⚖️ Compare model performance
- 🎯 Predict employee satisfaction ratings

---

## 🔄 Machine Learning Workflow

```mermaid
flowchart TD
    A[📂 Dataset] --> B[🧹 Data Cleaning]
    B --> C[📊 Exploratory Data Analysis]
    C --> D[⚙️ Feature Engineering]
    D --> E[🤖 Model Training]
    E --> F[📈 Model Evaluation]
    F --> G[🔮 Prediction]
```

---

## 🗂️ Dataset Information

| Attribute | Details |
|---|---|
| **Original Records** | 1,030 |
| **Records After Cleaning** | 984 |
| **Total Columns** | 9 |
| **Input Features** | 7 |
| **Target Variable** | `Satisfaction_Rating` (scale of 1–5) |
| **Missing Values (Department)** | 39 |
| **Missing Values (Salary_PKR)** | 44 |
| **Missing Values (Manager_Support)** | 41 |
| **Duplicate Records Found** | 26 |
| **Data Issues Present** | Missing values, duplicate rows, inconsistent department naming, invalid age/salary entries |

**Feature columns:**

| Column | Description |
|---|---|
| `Department` | Department the employee belongs to |
| `Age` | Age of the employee |
| `Experience_Years` | Total years of work experience |
| `Salary_PKR` | Employee salary in PKR |
| `Work_Life_Balance` | Work-life balance rating |
| `Manager_Support` | Manager support rating |
| `Promotion_Last_2Y` | Whether the employee was promoted in the last 2 years (Yes/No) |
| `Satisfaction_Rating` | 🎯 Target variable — satisfaction rating (1–5) |

---

## 🧹 Data Cleaning

The following cleaning steps were performed to prepare the dataset for analysis:

- **Missing Value Handling**
  - `Department` — filled using **Mode** (categorical feature)
  - `Salary_PKR` — filled using **Median** (numerical, less affected by outliers)
  - `Manager_Support` — filled using **Median** (ordinal numerical feature)
- **Duplicate Removal** — 26 duplicate rows identified and removed (1,030 → 1,004 rows)
- **Standardization**
  - Department names converted to lowercase and stripped of extra whitespace
  - Inconsistent department names standardized (e.g., "human resources" → "hr", "information technology" → "it", "finance department" → "finance")
- **Data Validation**
  - Removed rows where `Age` was less than 18
  - Removed rows where `Salary_PKR` was less than or equal to 0
  - Final cleaned dataset: **984 rows**

---

## 📊 Exploratory Data Analysis

The following visualizations were created to understand the dataset and extract insights:

| Visualization | Insight Extracted |
|---|---|
| **Missing Values Heatmap** | Visualized the location and extent of missing data across columns before cleaning |
| **Satisfaction Rating Count Plot** | Showed the distribution of employees across satisfaction levels 1–5 |
| **Department Count Plot** | Displayed the number of employees in each department |
| **Correlation Heatmap** | Identified relationships between numerical features prior to model training |
| **Salary Distribution (Histogram)** | Showed the spread and shape of employee salaries |
| **Age Distribution (Histogram)** | Showed the age range and concentration of employees |
| **Salary vs. Satisfaction Boxplot** | Compared salary ranges across different satisfaction rating groups |

---

## ⚙️ Feature Engineering

- **Label Encoding**
  - `Department` converted into numeric values
  - `Promotion_Last_2Y` (Yes/No) converted into numeric values
- **Feature Selection**
  - `X` — `input features excluding Employee_ID and Satisfaction_Rating`
  - `y` — `Satisfaction_Rating` (target variable)
- **Train-Test Split** — 80% training data, 20% testing data (`random_state=42` for reproducibility)
- **Feature Scaling** — `StandardScaler` applied to normalize feature values before model training

---

## 🤖 Machine Learning Models

Five classification models were trained and evaluated on the same dataset:

| Model | Purpose | Accuracy |
|---|---|:---:|
| 🏆 **Decision Tree** | Best-performing model, selected for final prediction | **87.31%** |
| Random Forest | Ensemble-based classification | 85.79% |
| Logistic Regression | Baseline linear classification | 65.48% |
| SVM | Support Vector classification | 64.97% |
| KNN | Distance-based classification | 59.39% |

---

## 📈 Model Evaluation

The **Decision Tree** model (best performer) was evaluated using the following metrics:

**Overall Accuracy:** `87.31%`

**Classification Report**

| Class | Precision | Recall | F1-score | Support |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.93 | 0.85 | 0.89 | 46 |
| 2 | 0.80 | 0.87 | 0.83 | 46 |
| 3 | 0.88 | 0.83 | 0.85 | 42 |
| 4 | 0.83 | 0.88 | 0.86 | 34 |
| 5 | 0.97 | 0.97 | 0.97 | 29 |

| Metric | Value |
|---|---|
| Accuracy | 0.87 |
| Macro Avg (Precision / Recall / F1) | 0.88 / 0.88 / 0.88 |
| Weighted Avg (Precision / Recall / F1) | 0.88 / 0.87 / 0.87 |
| Total Support | 197 |

**Confusion Matrix** — generated to visualize actual vs. predicted satisfaction ratings on the test set (see Screenshots section).

**Feature Importance** (Decision Tree)

| Feature | Importance |
|---|---:|
| Salary_PKR | 0.308668 |
| Work_Life_Balance | 0.246282 |
| Manager_Support | 0.225490 |
| Promotion_Last_2Y | 0.141687 |
| Age | 0.035347 |
| Experience_Years | 0.030951 |
| Department | 0.011575 |

`Salary_PKR`, `Work_Life_Balance`, and `Manager_Support` were the strongest predictors of employee satisfaction.

---

## ✅ Project Results

<table>
<tr>
<td align="center">🧹<br><b>Dataset Cleaned</b><br>Successfully handled missing values, duplicates, and invalid entries</td>
<td align="center">🤖<br><b>Models Trained</b><br>Five ML models trained and compared on the same dataset</td>
</tr>
<tr>
<td align="center">🏆<br><b>Best Model Selected</b><br>Decision Tree chosen with 87.31% accuracy</td>
<td align="center">🔮<br><b>Satisfaction Predicted</b><br>Model successfully predicts employee satisfaction from new input data</td>
</tr>
</table>

---

## 🛠️ Technologies Used

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)](#)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](#)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white)](#)
[![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat-square)](#)
[![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](#)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](#)
[![Joblib](https://img.shields.io/badge/Joblib-Model%20Persistence-4B8BBE?style=flat-square)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](#)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](#)
[![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](#)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](#)
[![Minikube](https://img.shields.io/badge/Minikube-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](#)

- **Pandas & NumPy** — Data loading, cleaning, and manipulation
- **Matplotlib & Seaborn** — Visualization and exploratory data analysis
- **Scikit-Learn** — Label encoding, scaling, train-test split, model training, and evaluation
- **Joblib** — Saving and loading the trained model, encoders, and scaler
- **Jupyter Notebook** — Interactive development environment
- **FastAPI** — Backend REST API handling validation, encoding, scaling, model inference, and prediction responses
- **Streamlit** — Frontend web application for collecting user input and displaying predictions
- **Docker** — Containerizing the backend and frontend services independently
- **Docker Compose** — Orchestrating and networking the backend and frontend containers together
- **Kubernetes (Minikube)** — Deploying and orchestrating the containerized backend and frontend as Pods/Services on a local Kubernetes cluster

### 🐋 Docker Hub Images

Pre-built, production-ready images for this project are published on Docker Hub:

| Service | Docker Hub Repository |
|---|---|
| 🔧 Backend API | [rizwanahmeddev/employee-satisfaction-api](https://hub.docker.com/r/rizwanahmeddev/employee-satisfaction-api) |
| 🎨 Frontend | [rizwanahmeddev/employee-satisfaction-frontend](https://hub.docker.com/r/rizwanahmeddev/employee-satisfaction-frontend) |

---

## 📁 Project Structure

```
employee-job-satisfaction-prediction/
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                     # FastAPI app — validation, encoding, scaling, inference
│   ├── employee_satisfaction_model.pkl
│   ├── department_encoder.pkl
│   ├── promotion_encoder.pkl
│   ├── feature_columns.pkl
│   └── scaler.pkl
│
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py                      # Streamlit app — collects input, calls backend API
│
├── k8s/
│   ├── backend-deployment.yaml     # Kubernetes Deployment for the backend (FastAPI + ML model)
│   ├── backend-service.yaml        # ClusterIP Service exposing the backend inside the cluster
│   ├── frontend-deployment.yaml    # Kubernetes Deployment for the frontend (Streamlit)
│   └── frontend-service.yaml       # NodePort Service exposing the frontend to the user
│
├── dataset/
│   └── NGC_Employee_Job_Satisfaction_Messy_Dataset_1000Rows.csv
│
├── notebook/
│   └── employee_satisfication_prediction.ipynb
│
├── images/
│   └── (EDA charts, confusion matrix, feature importance plots)
│
├── docker-compose.yml               # Orchestrates backend + frontend services
├── .gitignore
└── README.md
```

---

## 🏗️ Application Architecture

The application now follows a decoupled, containerized architecture. The Streamlit frontend never loads the ML model directly — all validation, encoding, scaling, and inference are handled by the FastAPI backend.

```
User → Streamlit Frontend → FastAPI Backend → ML Model → Prediction Response
```

- **Streamlit Frontend** — Collects employee details from the user and sends a prediction request to the backend
- **FastAPI Backend** — Validates the input, applies encoding and scaling, runs model inference, and returns the prediction
- **Docker Compose** — Builds and runs both services together on a shared network, so the frontend can reach the backend simply by its service name (`backend`)

This same decoupled design carries over into the Kubernetes deployment described below, with Docker Compose services replaced by Kubernetes Deployments and Services.

---

## 🚀 Installation

There are two ways to work with this project: the traditional Python/Jupyter workflow (for exploring the notebook and retraining the model) and the **Docker Compose workflow** (for running the complete FastAPI + Streamlit application). Docker Compose is the recommended way to run the full application locally. For a Kubernetes-based local deployment, see the **Kubernetes Deployment with Minikube** section below.

### Option 1: Traditional Python / Jupyter Workflow

> **Note:** This repo doesn't ship a single root-level `requirements.txt` — dependencies live separately under `backend/requirements.txt` and `frontend/requirements.txt`. To explore and re-run the notebook, install the notebook dependencies directly:

```bash
# Clone the repository
git clone https://github.com/rizwanahmed786508/Employee-Job-Satisfaction-Prediction.git

# Navigate to the project directory
cd Employee-Job-Satisfaction-Prediction

pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter

# Launch Jupyter Notebook
jupyter notebook notebook/employee_satisfication_prediction.ipynb
```

### Option 2: Docker Compose Workflow (Recommended)

See the **Run with Docker Compose** and **Run with Docker Hub Images** sections below for full setup instructions.

### Option 3: Kubernetes / Minikube Workflow

See the **Kubernetes Deployment with Minikube** section below for full setup instructions.

---

## 🐳 Run with Docker Compose

The complete application (FastAPI backend + Streamlit frontend) can be run with a single command using Docker Compose.

**Prerequisites:** Docker must be installed on your machine.

```bash
# Clone the repository
git clone https://github.com/rizwanahmed786508/Employee-Job-Satisfaction-Prediction.git

# Navigate to the root directory containing docker-compose.yml
cd Employee-Job-Satisfaction-Prediction

# Build and start both services
docker compose up
```

Once the containers are running:

- **Streamlit Frontend** → [http://localhost:8501](http://localhost:8501)
- **FastAPI Backend** → runs on port `8000`
- **Swagger API Docs** → [http://localhost:8000/docs](http://localhost:8000/docs)

Docker Compose automatically creates a shared network for the two services, so the frontend can reach the backend at `http://backend:8000` without any manual network configuration — there's no need to expose or hardcode IP addresses.

---

## 🐳 Run with Docker Hub Images

Prefer not to build the images locally? The backend and frontend are also published as pre-built images on Docker Hub, so you can run the full application without cloning the source or building anything yourself.

- 🔧 [Backend Docker Image](https://hub.docker.com/r/rizwanahmeddev/employee-satisfaction-api) — `rizwanahmeddev/employee-satisfaction-api`
- 🎨 [Frontend Docker Image](https://hub.docker.com/r/rizwanahmeddev/employee-satisfaction-frontend) — `rizwanahmeddev/employee-satisfaction-frontend`

**Step 1 — Pull the images:**

```bash
docker pull rizwanahmeddev/employee-satisfaction-api:latest
docker pull rizwanahmeddev/employee-satisfaction-frontend:latest
```

**Step 2 — Point `docker-compose.yml` to the pulled images** instead of building locally:

```yaml
services:

  backend:
    image: rizwanahmeddev/employee-satisfaction-api:latest
    container_name: backend
    ports:
      - "8000:8000"

  frontend:
    image: rizwanahmeddev/employee-satisfaction-frontend:latest
    container_name: frontend
    ports:
      - "8501:8501"
    depends_on:
      - backend
```

**Step 3 — Start the application:**

```bash
docker compose up
```

Once running, the same URLs apply as with the local-build workflow:

- **Streamlit Frontend** → [http://localhost:8501](http://localhost:8501)
- **FastAPI Backend** → [http://localhost:8000](http://localhost:8000)
- **Swagger API Documentation** → [http://localhost:8000/docs](http://localhost:8000/docs)

Just like the local-build setup, Docker Compose automatically creates a shared network for the two services, and the frontend communicates with the backend using the Docker Compose service name `http://backend:8000`. With this approach, there is **no need to build the Docker images manually** — Compose simply pulls and runs the published Docker Hub images directly.

---

## ☸️ Kubernetes Deployment with Minikube

In addition to Docker Compose, this project has been **successfully deployed and tested on a local Kubernetes cluster using Minikube**. This demonstrates how the same containerized backend and frontend services can be orchestrated using Kubernetes primitives (Deployments, Pods, and Services) instead of Docker Compose — a step closer to how the application would be managed in a real cluster environment.

> **Note:** This Kubernetes setup was built and verified **locally using Minikube for learning and testing purposes only**. It is **not** deployed to a production or cloud-managed cluster.

### Why Kubernetes / Minikube?

Docker Compose works well for running the two containers together on a single machine, but it doesn't reflect how containerized applications are typically operated at scale. Kubernetes was introduced into this project to:

- Practice deploying a multi-service ML application (frontend + backend) as independent **Pods** managed by **Deployments**
- Understand how internal service-to-service communication works using Kubernetes **Services** (`ClusterIP`) instead of Docker Compose's default network
- Understand how an application is exposed to external users using a **NodePort** Service
- Gain hands-on experience with core Kubernetes objects (Deployment, Pod, Service) using **Minikube** as a lightweight, local, single-node cluster
- Build a foundation for future cloud-based Kubernetes deployment (e.g., AKS, EKS, GKE)

### Kubernetes Architecture

The Kubernetes setup mirrors the same decoupled frontend/backend design used in Docker Compose, but each service is managed by its own **Deployment** and exposed through its own **Service**:

| Component | Kubernetes Object | Purpose |
|---|---|---|
| Frontend Deployment | `Deployment` | Manages the Streamlit frontend Pod(s), ensuring the desired number of replicas stay running |
| Frontend Pod | `Pod` | Runs the Streamlit frontend container |
| Frontend Service | `Service (NodePort)` | Exposes the frontend outside the cluster so the user can access it in a browser |
| Backend Deployment | `Deployment` | Manages the FastAPI backend Pod(s), ensuring the desired number of replicas stay running |
| Backend Pod | `Pod` | Runs the FastAPI backend container, including the ML model, encoders, and scaler |
| Backend Service | `Service (ClusterIP)` | Exposes the backend **internally within the cluster only**, so the frontend Pod can reach it |

```mermaid
flowchart TD
    U[👤 User Browser] -->|NodePort| FS[🌐 Frontend Service - NodePort]
    FS --> FP[🎨 Frontend Pod - Streamlit]
    FP -->|http://backend:8000| BS[🔒 Backend Service - ClusterIP]
    BS --> BP[🔧 Backend Pod - FastAPI]
    BP --> M[🤖 ML Model]
    M --> R[🔮 Prediction Response]
    R --> FP
    FP --> U
```

### Communication Flow

The end-to-end request flow inside the Minikube cluster is as follows:

```
User → Frontend Service (NodePort) → Frontend Pod (Streamlit)
     → Backend Service (ClusterIP) → Backend Pod (FastAPI)
     → ML Model → Prediction Response
```

1. The **user** accesses the app through the Frontend Service's NodePort URL (provided by `minikube service frontend`).
2. The **Frontend Service** routes the request to the running **Frontend Pod** (Streamlit app).
3. The **Frontend Pod** sends the employee input data to the backend over the internal cluster network.
4. The **Backend Service** (ClusterIP) routes that internal request to the running **Backend Pod** (FastAPI app).
5. The **Backend Pod** validates the input, applies encoding/scaling, and runs inference using the trained **ML Model**.
6. The **prediction response** flows back through the Backend Service → Frontend Pod → Frontend Service → User.

### Frontend-to-Backend Communication

Inside the cluster, the frontend does not use `localhost` or a hardcoded IP address to reach the backend. Instead, it uses the **Kubernetes Service name** for the backend, which Kubernetes automatically resolves via internal DNS:

```python
API_URL = "http://backend:8000"
```

Here, `backend` is the **name of the Backend ClusterIP Service** defined in `k8s/backend-service.yaml`. Kubernetes' internal DNS automatically resolves `backend` to the correct Pod IP(s), so the frontend can reliably reach the backend regardless of which node or Pod it is scheduled on — the same principle used by Docker Compose's service-name networking, just implemented through Kubernetes Service discovery instead.

### Minikube Deployment Steps

**Prerequisites:** `minikube`, `kubectl`, and Docker must be installed, and the backend/frontend images must already be built (locally or pulled from Docker Hub).

**Step 1 — Start Minikube:**

```bash
minikube start
```

**Step 2 — Load the Docker images into Minikube's local image cache:**

```bash
minikube image load rizwanahmeddev/employee-satisfaction-api:latest
minikube image load rizwanahmeddev/employee-satisfaction-frontend:latest
```

**Step 3 — Deploy the backend (Deployment + ClusterIP Service):**

```bash
kubectl apply -f k8s/backend-deployment.yaml
kubectl apply -f k8s/backend-service.yaml
```

**Step 4 — Deploy the frontend (Deployment + NodePort Service):**

```bash
kubectl apply -f k8s/frontend-deployment.yaml
kubectl apply -f k8s/frontend-service.yaml
```

**Step 5 — Verify that the Pods are running:**

```bash
kubectl get pods
```

**Step 6 — Verify that the Services were created correctly:**

```bash
kubectl get services
```

**Step 7 — Open the frontend in the browser via Minikube:**

```bash
minikube service frontend
```

This command opens the Streamlit frontend (exposed through the NodePort Service) directly in the default browser, tunneling to the correct Minikube node port.

### ✅ Local Testing Result

This Kubernetes setup was **successfully built and tested end-to-end on a local Minikube cluster**:

- Both the backend and frontend Pods started and reached a `Running` state
- The Frontend Service (NodePort) was reachable from the host machine via `minikube service frontend`
- The Frontend Pod successfully communicated with the Backend Pod through the `http://backend:8000` ClusterIP Service
- Employee details submitted through the Streamlit UI were correctly sent to the FastAPI backend, processed by the trained ML model, and a **predicted satisfaction rating was returned and displayed successfully**

This confirms the containerized ML application works correctly when orchestrated by Kubernetes, in addition to Docker Compose.

> ⚠️ **Scope note:** This deployment was performed and verified **only on a local Minikube cluster** for learning/testing purposes. No cloud provider, ingress controller, or production-grade cluster (e.g., AKS, EKS, GKE) was used or claimed.

### Docker Compose vs. Kubernetes (Minikube) — In This Project

| Aspect | Docker Compose | Kubernetes (Minikube) |
|---|---|---|
| **Orchestration unit** | Containers, managed together via `docker-compose.yml` | Pods, managed by Deployments |
| **Scaling** | Manual, limited to `docker compose up --scale` | Native support for replica counts via Deployment specs |
| **Service discovery** | Service name resolved via Compose's built-in network (`backend`) | Service name resolved via Kubernetes internal DNS (`backend`) |
| **Exposing the frontend** | Port mapping (`8501:8501`) directly in `docker-compose.yml` | Dedicated NodePort `Service` object (`frontend-service.yaml`) |
| **Exposing the backend** | Port mapping (`8000:8000`), reachable from host too | ClusterIP `Service`, reachable **only inside the cluster** |
| **Self-healing** | Not built-in — a crashed container stays down unless restarted manually | Built-in — Deployment automatically recreates a crashed Pod |
| **Setup complexity** | Simple, single command (`docker compose up`) | More steps involved (image loading, manifests, `kubectl apply`) |
| **Best suited for** | Quick local development and demos | Practicing/learning cluster-style orchestration locally |
| **Production readiness (in this project)** | Not intended for production | Only tested locally via Minikube — **not deployed to production** |

In short: Docker Compose is used here for the simplest local run of the two services together, while the Kubernetes/Minikube setup demonstrates how the same application could be managed by a container orchestrator, with independent scaling, self-healing Pods, and explicit internal vs. external service exposure — all verified locally rather than in a live cloud environment.

---

## ▶️ Usage

1. Open `employee_satisfication_prediction.ipynb` in Jupyter Notebook.
2. Run all cells sequentially to reproduce data cleaning, EDA, feature engineering, model training, and evaluation.
3. The trained model, encoders, and scaler are saved as `.pkl` files using Joblib.
4. Use the prediction section of the notebook to input new employee details (department, age, experience, salary, work-life balance, manager support, and promotion status) and generate a predicted satisfaction rating (1–5), along with its corresponding label (e.g., "Very Dissatisfied" to "Highly Satisfied").
5. Alternatively, once the app is running via Docker Compose (either built locally or pulled from Docker Hub), open the Streamlit frontend in your browser, enter the employee details in the form, and submit — the request is sent to the FastAPI backend, which returns the predicted satisfaction rating.
6. Alternatively, deploy the application to a local Kubernetes cluster using Minikube (see **Kubernetes Deployment with Minikube** above), then run `minikube service frontend` to open the Streamlit UI and submit employee details the same way.

---

## 🔮 Future Improvements

- 📊 Use real organizational employee survey data
- 🎛️ Perform hyperparameter tuning to further improve model performance
- ☁️ Deploy the Dockerized application to a cloud platform (e.g., AWS) for public access
- ☸️ Extend the current local Minikube setup to a managed cloud Kubernetes cluster (e.g., AKS, EKS, GKE) with an Ingress controller
- 📈 Build a Power BI dashboard for HR analytics
- 🔍 Add SHAP explainability for transparent, interpretable predictions
- 🧠 Compare results against deep learning approaches

---

## 💼 Business Impact

This project demonstrates how predictive modeling can directly support HR functions:

- **Employee Retention** — Identify employees at risk of dissatisfaction before they consider leaving
- **HR Analytics** — Provide data-backed insights instead of relying purely on intuition
- **Employee Engagement** — Understand which workplace factors most influence satisfaction
- **Workforce Planning** — Support proactive planning around promotions, compensation, and support structures
- **Decision Support** — Give HR departments a practical tool to guide satisfaction-related interventions

---

## 🎓 Key Learning Outcomes

- Handling real-world messy data, including missing values, duplicates, and inconsistent entries
- Applying appropriate imputation strategies (Mode, Median) based on feature type
- Performing exploratory data analysis to uncover patterns and relationships
- Encoding categorical features and scaling numerical features for machine learning
- Training and comparing multiple classification algorithms on the same dataset
- Evaluating models using accuracy, classification reports, confusion matrices, and feature importance
- Saving and reusing trained models for future predictions using Joblib
- Understanding the complete, end-to-end Machine Learning pipeline from raw data to prediction
- Containerizing a multi-service ML application with Docker and orchestrating it with Docker Compose
- Deploying and testing the same containerized application on a local Kubernetes cluster using Minikube, including Deployments, Pods, ClusterIP, and NodePort Services

## 📸 Project Screenshots

### 🧹 Data Distribution
![Data Distribution](images/distribution.png)

### 📈 Missing Values Heatmap
![Missing Values](images/missing_values_heatmap.png)

### 🔥 Correlation Heatmap
![Correlation Heatmap](images/feature_correlation_heatmap.png)

### 📉 Salary Distribution
![Salary Distribution](images/salary_distribution.png)

### 👥 Department Distribution
![Department Distribution](images/department_distribution.png)

### ⭐ Satisfaction Distribution
![Satisfaction Distribution](images/satisfaction_distribution.png)

### 🤖 Model Comparison
![Model Comparison](images/model_comparison.png)

### 🎯 Feature Importance
![Feature Importance](images/feature_importance.png)

### 📊 Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### ✅ Prediction Output
![Prediction Output](images/prediction_output.png)

---

## 👤 Author

<div align="center">

### **Rizwan Ahmed**

Software Engineering Student &nbsp;|&nbsp; Machine Learning Engineer &nbsp;|&nbsp; Data Science Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rizwanahmed786508)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rizwanahmed78)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:rizwanmb310@gmail.com)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/rizwanahmedlund)

</div>

---

<div align="center">

### ⭐ If you found this project helpful, please consider giving it a Star!

**Made with ❤️ by Rizwan Ahmed**

</div>
