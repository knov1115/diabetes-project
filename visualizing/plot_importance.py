import pandas as pd
import matplotlib.pyplot as plt
import joblib
from training.config import DATA_PATH, FEATURES, MODEL_SAVE_PATH

def plot_feature_importance():
    # Load the trained model
    model = joblib.load(MODEL_SAVE_PATH)

    # Get feature importances
    importances = model.feature_importances_
    feature_df = pd.DataFrame({'Feature': FEATURES, 'Importance': importances})
    feature_df = feature_df.sort_values(by='Importance', ascending=False)


    # Plotting
    plt.figure(figsize=(10, 6))
    plt.barh(feature_df['Feature'], feature_df['Importance'], color='skyblue')
    plt.xlabel('Feature Importance')
    plt.title('Feature Importance from Random Forest Model')
    plt.gca().invert_yaxis()  
    

    plot_path = 'visualizing/plots/feature_importance.png'
    plt.savefig(plot_path)
    
    
    plt.show()

if __name__ == "__main__":
    plot_feature_importance()    