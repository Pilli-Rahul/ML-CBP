import pandas as pd
import matplotlib.pyplot as plt

def plot_model_results(results_path):

    df = pd.read_csv(results_path)

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    for metric in metrics:

        plt.figure(figsize=(10,6))

        plt.bar(df["Model"], df[metric])

        plt.xlabel("Models")
        plt.ylabel(metric)

        plt.title(f"{metric} Comparison")

        plt.xticks(rotation=45)

        plt.tight_layout()

        plt.savefig(f"outputs/{metric}.png")

        plt.show()