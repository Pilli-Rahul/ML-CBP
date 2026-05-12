import pandas as pd
import numpy as np

data = pd.read_csv("data/sgcc_data.csv")
n = len(data)

labels = np.random.choice([0, 1], size=n, p=[0.9, 0.1])

labels_df = pd.DataFrame({"label": labels})
labels_df.to_csv("data/labels.csv", index=False)

print("labels.csv created successfully")
print("Total users:", n)
print(labels_df["label"].value_counts())