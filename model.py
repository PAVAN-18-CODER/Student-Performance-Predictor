import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ──────────────────────────────────────────────
# 1. Load Dataset
# ──────────────────────────────────────────────
def load_data(path="data/student_data.csv"):
    df = pd.read_csv(path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

# ──────────────────────────────────────────────
# 2. Preprocess
# ──────────────────────────────────────────────
def preprocess(df):
    df = df.dropna()

    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])

    X = df.drop("performance", axis=1)
    y = df["performance"]
    return X, y

# ──────────────────────────────────────────────
# 3. Train Model
# ──────────────────────────────────────────────
def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()
    print("Confusion matrix saved to outputs/confusion_matrix.png")

    # Feature Importance
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances.sort_values().plot(kind="barh", figsize=(8, 5), color="steelblue")
    plt.title("Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png")
    plt.close()
    print("Feature importance plot saved to outputs/feature_importance.png")

    return model

# ──────────────────────────────────────────────
# 4. Save Model
# ──────────────────────────────────────────────
def save_model(model, path="outputs/model.pkl"):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

# ──────────────────────────────────────────────
# 5. Predict
# ──────────────────────────────────────────────
def predict(model, sample: dict):
    df = pd.DataFrame([sample])
    result = model.predict(df)
    labels = {0: "Low", 1: "Medium", 2: "High"}
    print(f"\nPredicted Performance: {labels.get(result[0], result[0])}")
    return result

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    X, y = preprocess(df)
    model = train(X, y)
    save_model(model)

    # Sample prediction
    sample = {
        "study_hours": 6,
        "attendance": 85,
        "assignments_completed": 90,
        "sleep_hours": 7,
        "extracurricular": 1,
        "previous_score": 78
    }
    predict(model, sample)
