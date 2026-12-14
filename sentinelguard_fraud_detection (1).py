"""
SentinelGuard - Educational Banking Transaction Fraud Detection
Student: SP Jitesh Kiran | Course: Artificial Intelligence

Dataset:
  Download the public Credit Card Fraud Detection dataset from Kaggle:
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  Save creditcard.csv in the same folder as this script.

This is an academic demonstration using a public, anonymized dataset.
It is NOT a real banking fraud prevention system.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, average_precision_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

DATA_FILE = "creditcard.csv"
TARGET = "Class"  # 0 = non-fraud, 1 = fraud

def main():
    df = pd.read_csv(DATA_FILE)
    if TARGET not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # The public dataset contains anonymized PCA features V1...V28,
    # plus Time and Amount. Scale Time and Amount; impute missing values.
    numeric_features = list(X.columns)
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ],
        remainder="drop"
    )

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    clf = Pipeline([("preprocess", preprocess), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    clf.fit(X_train, y_train)

    predictions = clf.predict(X_test)
    probabilities = clf.predict_proba(X_test)[:, 1]

    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    print("\nClassification report:\n",
          classification_report(y_test, predictions, zero_division=0))
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1-score:", f1_score(y_test, predictions, zero_division=0))
    print("Average precision (PR area):",
          average_precision_score(y_test, probabilities))

    joblib.dump(clf, "sentinelguard_model.joblib")
    print("\nSaved model: sentinelguard_model.joblib")

if __name__ == "__main__":
    main()
