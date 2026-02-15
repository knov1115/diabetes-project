from xgboost import XGBClassifier
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV

from training.config import DATA_PATH, FEATURES, TARGET, THRESHOLD, XGB_MODEL_SAVE_PATH
from training.utils import print_summary, print_xgboost_summary, save_model


def run_xgboost_training():
    print("Starting XGBoost training...")
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )
    xgb = XGBClassifier(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1]
    }
    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=5, n_jobs=-1, verbose=0, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # Thresholding lowered to 0.3 to improve recall (False Negatives)
    y_probs = best_model.predict_proba(X_test)[:, 1]
    y_pred_thresholded = (y_probs >= THRESHOLD).astype(int)

    # Save and report
    print_summary(y_test, y_pred, y_pred_thresholded, grid_search.best_params_, grid_search.best_score_)
    save_model(best_model, XGB_MODEL_SAVE_PATH)
    print("XGBoost model trained and saved successfully.")

if __name__ == "__main__":
    run_xgboost_training()
