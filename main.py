import os
import pandas as pd

from src.data_preprocessing import load_data
from src.feature_engineering import create_features
from src.train_models import train_models
from src.visualization import plot_model_results

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

DATA_PATH = "data/sgcc_data.csv"
LABELS_PATH = "data/labels.csv"

data, labels = load_data(DATA_PATH, LABELS_PATH)

X = create_features(data)
y = labels["label"]

# Match same number of rows
min_len = min(len(X), len(y))
X = X.iloc[:min_len]
y = y.iloc[:min_len]

print("\nFeature data shape:", X.shape)
print("Label data shape:", y.shape)

results_df = train_models(X, y)

results_df.to_csv("outputs/model_results.csv", index=False)

print("\nFinal Model Results:")
print(results_df)

plot_model_results("outputs/model_results.csv")

print("\nProject executed successfully!")
print("Results saved in outputs/model_results.csv")
print("Graph saved in outputs/model_comparison.png")
print("Best model saved in models/best_model.pkl")