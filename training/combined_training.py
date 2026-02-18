import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from training.config import DATA_PATH, FEATURES, MODEL_SAVE_PATH, TARGET, THRESHOLD, XGB_MODEL_SAVE_PATH
from training.utils import save_model


def run_combined_training():

    df = pd.read_csv(DATA_PATH)
    _, X_test, _, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )

    # Load models
    rf_model = joblib.load(MODEL_SAVE_PATH)
    xgb_model = joblib.load(XGB_MODEL_SAVE_PATH)


    # Get probabilities from both models
    rf_probs = rf_model.predict_proba(X_test)[:, 1] # RF modell valószínűsége
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1] # XGBoost modell valószínűsége

    # Combine probabilities with weighted average
    # combined_probs = 0.8 * rf_probs + 0.2 * xgb_probs
    # y_pred_ensemble = (combined_probs >= THRESHOLD).astype(int)

    max_probs = np.maximum(rf_probs, xgb_probs)
    y_pred_ensemble = (max_probs >= THRESHOLD).astype(int)



    # Save combined predictions
    save_model(y_pred_ensemble, 'models/combined_predictions.pkl')

    return max_probs

if __name__ == "__main__":
    run_combined_training()