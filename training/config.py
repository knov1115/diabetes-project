

DATA_PATH = 'data/cleaned_diabetes.csv'
MODEL_SAVE_PATH = 'models/diabetes_rf_model.pkl'
XGB_MODEL_SAVE_PATH = 'models/diabetes_xgb_model.pkl'

# Hyperparameter tuning grid
PARAM_GRID = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'criterion': ['gini', 'entropy']
}

# Features used for training
FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
TARGET = 'Outcome'

THRESHOLD = 0.3