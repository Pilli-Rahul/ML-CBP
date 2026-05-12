from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion_matrix(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5,5))

    plt.imshow(cm)

    plt.title("Confusion Matrix")

    plt.colorbar()

    labels = ["Normal", "Theft"]

    plt.xticks([0,1], labels)
    plt.yticks([0,1], labels)

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i,j],
                     ha='center',
                     va='center',
                     color='white')

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/confusion_matrix.png")

    plt.show()