import matplotlib.pyplot as plt

def plot_class_distribution(labels):

    counts = labels.value_counts()

    plt.figure(figsize=(5,5))

    plt.pie(
        counts,
        labels=["Normal", "Theft"],
        autopct="%1.1f%%"
    )

    plt.title("Class Distribution")

    plt.savefig("outputs/class_distribution.png")

    plt.show()