"""
Train the XGBoost diabetes-risk classification model.

Run:
    python train_model.py

Expected input:
    trail1.csv in the same directory, with target column Diabetes_binary
    and the 21 feature columns listed below.
"""
from pathlib import Path
import pickle
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    precision_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "trail1.csv"
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"
TARGET = "Diabetes_binary"

FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH.name}. Place trail1.csv beside train_model.py."
        )

    df = pd.read_csv(DATA_PATH)
    required = [TARGET] + FEATURES
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Keep only the columns used by the model, in a fixed order.
    data = df[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Remove rows with missing target labels; impute feature missing values
    # using training-set means to avoid leaking test-set information.
    data = data.dropna(subset=[TARGET])
    X = data[FEATURES]
    y = data[TARGET].astype(int)

    if set(y.unique()) - {0, 1}:
        raise ValueError("Diabetes_binary must contain only 0 and 1 labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    train_means = X_train.mean()
    X_train = X_train.fillna(train_means).fillna(0)
    X_test = X_test.fillna(train_means).fillna(0)

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"Rows used: {len(data):,}")
    print(f"Training rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision (positive class): {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall (positive class):    {recall_score(y_test, predictions, zero_division=0):.4f}")
    try:
        print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
    except ValueError:
        print("ROC-AUC could not be calculated for this test split.")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Bundle model + exact feature order + imputation values for the app.
    artifact = {
        "model": model,
        "features": FEATURES,
        "train_means": train_means.to_dict(),
        "target": TARGET,
    }
    with MODEL_PATH.open("wb") as file:
        pickle.dump(artifact, file)

    print(f"\nSaved model artifact to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
