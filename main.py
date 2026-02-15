
import streamlit as st
from training.model_training import run_training
from training.xgboost_model_training import run_xgboost_training
from visualizing.plot_importance import plot_feature_importance
from visualizing.plot_metrics import plot_confusion_matrix



def main():
    run_training()
    print("Training completed. Now plotting feature importance...")
    plot_feature_importance()
    print("Feature importance plotted successfully.")
    run_xgboost_training()
    print("XGBoost training completed and confusion matrix plotted successfully.")
    plot_confusion_matrix()
    print("Confusion matrix plotted successfully.")
    

if __name__ == "__main__":
    main()
        
