import pandas as pd
import numpy as np

def create_features(data):
    # Keep only numeric columns
    data = data.select_dtypes(include=["number"])
    # Drop non-consumption columns if present (identifier/label leakage).
    drop_cols = [col for col in data.columns if col.upper() in {"FLAG", "CONS_NO", "LABEL"}]
    if drop_cols:
        data = data.drop(columns=drop_cols)

    features = pd.DataFrame()

    features["mean_usage"] = data.mean(axis=1)
    features["std_usage"] = data.std(axis=1)
    features["max_usage"] = data.max(axis=1)
    features["min_usage"] = data.min(axis=1)
    features["median_usage"] = data.median(axis=1)
    features["zero_days"] = (data == 0).sum(axis=1)

    diff = data.diff(axis=1).fillna(0)
    features["max_drop"] = diff.min(axis=1)
    features["max_rise"] = diff.max(axis=1)

    features = features.fillna(0)

    return features
