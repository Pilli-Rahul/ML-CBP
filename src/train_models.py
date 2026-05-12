import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils import resample

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def _normalize_labels(y):
    if isinstance(y, pd.DataFrame):
        if "label" in y.columns:
            y = y["label"]
        elif "FLAG" in y.columns:
            y = y["FLAG"]
        else:
            y = y.iloc[:, 0]

    y = pd.Series(y).reset_index(drop=True)
    return y


def balance_data(X, y):
    X = X.reset_index(drop=True)
    y = _normalize_labels(y)

    data = X.copy()
    data["FLAG"] = y

    normal = data[data["FLAG"] == 0]
    theft = data[data["FLAG"] == 1]

    if len(normal) == 0 or len(theft) == 0:
        raise ValueError("Both classes (0 and 1) must exist in labels before balancing.")

    min_count = min(len(normal), len(theft))

    normal_balanced = resample(
        normal,
        replace=False,
        n_samples=min_count,
        random_state=42
    )

    theft_balanced = resample(
        theft,
        replace=False,
        n_samples=min_count,
        random_state=42
    )

    balanced_data = pd.concat([normal_balanced, theft_balanced])
    balanced_data = balanced_data.sample(frac=1, random_state=42).reset_index(drop=True)

    X_balanced = balanced_data.drop("FLAG", axis=1)
    y_balanced = balanced_data["FLAG"]

    print("Before balancing:")
    print(y.value_counts())

    print("\nAfter balancing:")
    print(y_balanced.value_counts())

    return X_balanced, y_balanced


def train_models(X, y):
    X, y = balance_data(X, y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = min(5, X_scaled.shape[1], X_scaled.shape[0])
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(
        X_pca,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ),
        "Perceptron": Perceptron(random_state=42)
    }

    results = []
    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():
        print("\nTraining:", name)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print(classification_report(y_test, y_pred, zero_division=0))

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(pca, "models/pca.pkl")

    print("\nBest Model:", best_name)

    return pd.DataFrame(results)
