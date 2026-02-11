import joblib
from sklearn.metrics import accuracy_score, classification_report


def save_model(model, path):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

def print_summary(y_test, y_pred, best_params, optimized_score):
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print(f"Best Hyperparameters: {best_params}")
    print(f"Optimized Accuracy: {optimized_score:.2f}")