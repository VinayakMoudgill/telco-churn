"""
Telco Customer Churn - training script.
Run:  python train.py
Output: models/churn_model.joblib, reports/metrics.json, reports/*.png
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay)
from xgboost import XGBClassifier

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]


def load_and_clean(path=DATA_PATH):
    df = pd.read_csv(path)
    # TotalCharges has blank strings for new customers (tenure = 0) -> convert to number, fill with 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = df.drop(columns=["customerID"])  # ID has no predictive value
    return df


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def get_models(pos_weight):
    # class_weight / scale_pos_weight handle the imbalance (~26% churn)
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                 eval_metric="logloss", random_state=RANDOM_STATE),
    }


def evaluate(y_true, y_pred, y_prob):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
    }


def main():
    df = load_and_clean()
    X, y = df.drop(columns="Churn"), df["Churn"]
    print(f"Data: {df.shape}, churn rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, model in get_models(pos_weight).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        m = evaluate(y_test, y_pred, y_prob)
        m["cv_roc_auc"] = round(float(cv_auc), 4)
        results[name], fitted[name] = m, pipe
        RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=ax)
        print(f"\n{name}: {m}")

    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("ROC Curve - Test Set")
    fig.savefig("reports/roc_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Pick best model by cross-validation ROC-AUC (not test set, to avoid choosing on test data)
    best_name = max(results, key=lambda k: results[k]["cv_roc_auc"])
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    y_pred = best.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion Matrix - {best_name}")
    fig.savefig("reports/confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Model comparison chart
    res_df = pd.DataFrame(results).T
    ax = res_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot.bar(figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1); ax.set_title("Model Comparison (Test Set)"); ax.legend(loc="lower right")
    plt.savefig("reports/model_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()

    joblib.dump({"pipeline": best, "model_name": best_name,
                 "num_cols": NUM_COLS, "cat_cols": CAT_COLS}, "models/churn_model.joblib")
    with open("reports/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)
    print("Saved model -> models/churn_model.joblib")


if __name__ == "__main__":
    main()
