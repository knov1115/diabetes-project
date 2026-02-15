import pandas as pd

from training.utils import save_model, print_summary
from training.config import FEATURES, DATA_PATH, TARGET, PARAM_GRID, MODEL_SAVE_PATH, THRESHOLD
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

import warnings
warnings.filterwarnings('ignore')


def run_training():
    # Load and split
    df =pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
        )
    
    # Initialize and tune
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=PARAM_GRID, cv=5, n_jobs=-1, verbose=0, scoring='accuracy')

    grid_search.fit(X_train, y_train)

    # Evaluate
    best_model =grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # Thresholding lowered to 0.3 to improve recall (False Negatives)
    y_probs = best_model.predict_proba(X_test)[:, 1]
    y_pred_thresholded = (y_probs >= THRESHOLD).astype(int)


    # Save and report
    print_summary(y_test, y_pred, y_pred_thresholded, grid_search.best_params_, grid_search.best_score_)
    save_model(best_model, MODEL_SAVE_PATH)



if __name__ == "__main__":
    run_training()