


import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from training.config import DATA_PATH, FEATURES, MODEL_SAVE_PATH, TARGET, THRESHOLD, THRESHOLD, XGB_MODEL_SAVE_PATH


def plot_confusion_matrix(max_probs):
    
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_SAVE_PATH)
    xgb_model = joblib.load(XGB_MODEL_SAVE_PATH)
    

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


    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred_thresholded = (y_probs >= THRESHOLD).astype(int)
    cm_thresholded = confusion_matrix(y_test, y_pred_thresholded)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_thresholded, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Diabetic'], 
                yticklabels=['Healthy', 'Diabetic']
                )
    plt.title("Confusion Matrix (Thresholded)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    plot_thresholded_path = 'visualizing/plots/confusion_matrix_thresholded.png'
    plt.savefig(plot_thresholded_path)

    # XGBoost confusion matrix
    y_pred_xgb = xgb_model.predict(X_test)
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Diabetic'], 
                yticklabels=['Healthy', 'Diabetic']
                )
    plt.title("Confusion Matrix (XGBoost)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    plot_xgb_path = 'visualizing/plots/confusion_matrix_xgb.png'
    plt.savefig(plot_xgb_path)

    # XGBoost thresholded confusion matrix
    y_probs = xgb_model.predict_proba(X_test)[:, 1]
    y_pred_thresholded = (y_probs >= THRESHOLD).astype(int)
    cm_thresholded = confusion_matrix(y_test, y_pred_thresholded)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_thresholded, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Diabetic'], 
                yticklabels=['Healthy', 'Diabetic']
                )
    plt.title("Confusion Matrix (Thresholded)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    plot_thresholded_path = 'visualizing/plots/confusion_matrix_xgb_thresholded.png'
    plt.savefig(plot_thresholded_path)

    # Combined model confusion matrix
    #rf_probs = model.predict_proba(X_test)[:, 1]
    #xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    y_pred_ensemble = (max_probs >= THRESHOLD).astype(int)
    cm_ensemble = confusion_matrix(y_test, y_pred_ensemble)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_ensemble, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Diabetic'], 
                yticklabels=['Healthy', 'Diabetic']
                )
    plt.title("Confusion Matrix (Combined Max Prob Model)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    plot_ensemble_path = 'visualizing/plots/confusion_matrix_max_prob_combined.png'
    plt.savefig(plot_ensemble_path)
    

    

if __name__ == "__main__":
    plot_confusion_matrix()