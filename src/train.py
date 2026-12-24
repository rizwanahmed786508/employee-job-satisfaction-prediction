"""Clean the synthetic dataset, compare five models, save the best pipeline.

Run from the project folder:  python src/train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "synthetic_employee_satisfaction.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
IMAGES = ROOT / "images"

FEATURES = ["Department", "Age", "Experience_Years", "Salary_PKR",
            "Work_Life_Balance", "Manager_Support", "Promotion_Last_2Y"]
TARGET = "Satisfaction_Rating"
ALIASES = {"human resources": "hr", "information technology": "it",
           "finance department": "finance"}


def clean_data(raw):
    """Fix text values and drop duplicates and invalid rows.

    Missing values are kept here. The pipeline fills them using training data only.
    """
    df = raw.drop_duplicates().copy()
    df["Department"] = df["Department"].str.strip().str.lower().replace(ALIASES)
    df["Promotion_Last_2Y"] = df["Promotion_Last_2Y"].str.strip().str.lower().map(
        {"yes": 1, "no": 0})
    valid_salary = df["Salary_PKR"].isna() | (df["Salary_PKR"] > 0)
    return df[(df["Age"] >= 18) & valid_salary]


def make_pipeline(model):
    department = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("encode", OrdinalEncoder())])
    prepare = ColumnTransformer(
        [("department", department, ["Department"])],
        remainder=SimpleImputer(strategy="median"))
    return Pipeline([("prepare", prepare), ("scale", StandardScaler()),
                     ("model", model)])


def candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=42),
    }


def save_figure(name):
    plt.tight_layout()
    plt.savefig(IMAGES / name, dpi=130)
    plt.close()


def save_data_plots(raw, df):
    plt.figure(figsize=(10, 5))
    sns.heatmap(raw.isnull(), cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Values (raw data)")
    save_figure("missing_values_heatmap.png")

    for column, name, title in [
            (TARGET, "satisfaction_distribution.png", "Satisfaction Ratings"),
            ("Department", "department_distribution.png", "Employees per Department")]:
        plt.figure(figsize=(8, 5))
        sns.countplot(x=column, data=df)
        plt.title(title)
        save_figure(name)

    plt.figure(figsize=(8, 5))
    sns.histplot(df["Salary_PKR"].dropna(), bins=30, kde=True)
    plt.title("Salary Distribution")
    save_figure("salary_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.histplot(df["Age"], bins=20, kde=True)
    plt.title("Age Distribution")
    save_figure("distribution.png")

    plt.figure(figsize=(9, 7))
    sns.heatmap(df[FEATURES[1:] + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    save_figure("feature_correlation_heatmap.png")


def train(save_images=True):
    raw = pd.read_csv(DATA_PATH)
    df = clean_data(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42,
        stratify=df[TARGET])

    # The model is chosen by cross-validation on the training data only.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, fitted = {}, {}
    for name, model in candidates().items():
        pipeline = make_pipeline(model)
        cv = cross_val_score(pipeline, X_train, y_train, cv=folds,
                             scoring="f1_macro")
        fitted[name] = pipeline.fit(X_train, y_train)
        predicted = fitted[name].predict(X_test)
        results[name] = {
            "cv_macro_f1": float(cv.mean()),
            "test_accuracy": float(accuracy_score(y_test, predicted)),
            "test_macro_f1": float(f1_score(y_test, predicted, average="macro")),
        }

    best = max(results, key=lambda n: results[n]["cv_macro_f1"])
    baseline = DummyClassifier().fit(X_train, y_train)
    metrics = {
        "best_model": best,
        "rows_raw": len(raw), "rows_clean": len(df),
        "rows_train": len(X_train), "rows_test": len(X_test),
        "baseline_accuracy": float(accuracy_score(y_test, baseline.predict(X_test))),
        "models": results,
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(fitted[best], MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if save_images:
        IMAGES.mkdir(exist_ok=True)
        save_data_plots(raw, df)

        table = pd.DataFrame(results).T.sort_values("test_accuracy")
        table[["test_accuracy", "test_macro_f1"]].plot.barh(figsize=(8, 5))
        plt.title("Model Comparison (synthetic test data)")
        plt.xlim(0, 1)
        plt.legend(loc="lower right")
        save_figure("model_comparison.png")

        ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test,
                                              cmap="Blues")
        plt.title(f"Confusion Matrix - {best}")
        save_figure("confusion_matrix.png")

        tree_model = fitted[best].named_steps["model"]
        if hasattr(tree_model, "feature_importances_"):
            pd.Series(tree_model.feature_importances_, index=FEATURES).sort_values(
            ).plot.barh(figsize=(8, 5))
            plt.title(f"Feature Importance - {best}")
            save_figure("feature_importance.png")

    report = classification_report(y_test, fitted[best].predict(X_test))
    return metrics, report


if __name__ == "__main__":
    metrics, report = train()
    print(json.dumps(metrics, indent=2))
    print(report)
