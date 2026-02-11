


import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from training.config import DATA_PATH, FEATURES, MODEL_SAVE_PATH, TARGET


def plot_confusion_matrix():
    
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_SAVE_PATH)

    _, X_test, _, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Diabetic'], 
                yticklabels=['Healthy', 'Diabetic']
                )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    plot_path = 'visualizing/plots/confusion_matrix.png'
    plt.savefig(plot_path)

if __name__ == "__main__":
    plot_confusion_matrix()