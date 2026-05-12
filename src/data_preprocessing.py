import pandas as pd

def load_data(data_path, labels_path):
    data = pd.read_csv(data_path)
    labels = pd.read_csv(labels_path)

    print("Dataset loaded successfully")
    print("Data shape:", data.shape)
    print("Labels shape:", labels.shape)

    data = data.fillna(0)
    data = data.drop_duplicates()

    return data, labels