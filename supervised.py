"""
Supervised Learning Model
=========================
Reads CSV datasets from the 'datasets/' folder.
Expects a 'target' column as the dependent variable.
Trains classifiers or regressors based on target type.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
)

from utils import print_header, print_section, print_metric

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def load_datasets():
    """Load all CSV files from the datasets/ folder."""
    files = [f for f in os.listdir(DATASETS_DIR) if f.endswith(".csv")]
    if not files:
        print("  No CSV files found in datasets/")
        return []
    datasets = []
    for f in sorted(files):
        path = os.path.join(DATASETS_DIR, f)
        df = pd.read_csv(path)
        datasets.append((f, df))
        print(f"  Loaded: {f} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return datasets


def is_classification(series: pd.Series) -> bool:
    """Determine if the target is classification or regression."""
    if pd.api.types.is_string_dtype(series) or series.dtype.name == "category":
        return True
    if series.nunique() <= 20 and pd.api.types.is_integer_dtype(series):
        return True
    return False


def run_classification(X_train, X_test, y_train, y_test, label_names=None):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print_section("Classification Results")
    print_metric("Accuracy", accuracy_score(y_test, y_pred))
    print_metric("Precision (macro)", precision_score(y_test, y_pred, average="macro", zero_division=0))
    print_metric("Recall (macro)", recall_score(y_test, y_pred, average="macro", zero_division=0))
    print_metric("F1-Score (macro)", f1_score(y_test, y_pred, average="macro", zero_division=0))

    print_section("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    for row in cm:
        print(f"    {row}")

    print_section("Per-Class Report")
    report = classification_report(y_test, y_pred, target_names=label_names, zero_division=0)
    for line in report.split("\n"):
        if line.strip():
            print(f"    {line}")

    return model


def run_regression(X_train, X_test, y_train, y_test):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print_section("Regression Results")
    print_metric("R2 Score", r2_score(y_test, y_pred))
    print_metric("MAE", mean_absolute_error(y_test, y_pred))
    print_metric("RMSE", np.sqrt(mean_squared_error(y_test, y_pred)))
    print_metric("MSE", mean_squared_error(y_test, y_pred))

    return model


def print_feature_importance(model, feature_names, top_n=10):
    top_n = min(top_n, len(feature_names))
    print_section(f"Top {top_n} Most Important Features")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    for i, idx in enumerate(indices, 1):
        print(f"    {i}. {feature_names[idx]}: {importances[idx]:.4f}")


def analyze_dataset(name: str, df: pd.DataFrame):
    print_header(f"Dataset: {name}", "SUPERVISED")

    if "target" not in df.columns:
        print("  WARNING: No 'target' column found. Using the last column.")
        target_col = df.columns[-1]
    else:
        target_col = "target"

    print_section("Dataset Info")
    print_metric("Rows", df.shape[0])
    print_metric("Columns", df.shape[1])
    print_metric("Target variable", target_col)
    print_metric("Total null values", int(df.isnull().sum().sum()))

    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    # Detect task type BEFORE encoding
    classification = is_classification(y)
    task_type = "Classification" if classification else "Regression"
    print_metric("Detected task type", task_type)

    label_names = None
    if classification:
        if pd.api.types.is_string_dtype(y):
            le_target = LabelEncoder()
            label_names = sorted(y.unique().astype(str))
            y = le_target.fit_transform(y.astype(str))
        print_metric("Classes", int(pd.Series(y).nunique()))

    # Encode categorical feature columns
    for col in X.columns:
        if pd.api.types.is_string_dtype(X[col]) or X[col].dtype.name == "category":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Fill nulls
    X = X.fillna(X.median(numeric_only=True))

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print_metric("Training samples", len(X_train))
    print_metric("Test samples", len(X_test))

    if classification:
        model = run_classification(X_train, X_test, y_train, y_test, label_names)
    else:
        model = run_regression(X_train, X_test, y_train, y_test)

    print_feature_importance(model, list(df.drop(columns=[target_col]).columns))


def main():
    print("\n" + "=" * 60)
    print("  SUPERVISED LEARNING - Dataset Analysis")
    print("=" * 60)

    datasets = load_datasets()
    if not datasets:
        print("\n  No datasets found. Run generate_datasets.py first.")
        print("  Or place CSV files in the 'datasets/' folder with a")
        print("  'target' column for the dependent variable.\n")
        return

    # Only analyze datasets that have a target column
    analyzed = 0
    for name, df in datasets:
        if "target" in df.columns or len(df.columns) > 1:
            analyze_dataset(name, df)
            analyzed += 1

    print(f"\n{'=' * 60}")
    print(f"  Supervised analysis complete ({analyzed} datasets)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
