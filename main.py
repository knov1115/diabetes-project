
import streamlit as st
from training.combined_training import run_combined_training
from training.model_training import run_training
from training.xgboost_model_training import run_xgboost_training
from visualizing.diabetes_plot import plot_correlation_and_scatter
from visualizing.plot_importance import plot_feature_importance
from visualizing.plot_metrics import plot_confusion_matrix



def main():
    run_training()
    print("Training completed. Now plotting feature importance...")

    plot_correlation_and_scatter()
    print("Correlation and scatter plots displayed successfully.")

    plot_feature_importance()
    print("Feature importance plotted successfully.")

    run_xgboost_training()
    print("XGBoost training completed and confusion matrix plotted successfully.")

    probs = run_combined_training()
    print("Combined model training completed. Now plotting confusion matrix...")

    plot_confusion_matrix(probs)
    print("Confusion matrix plotted successfully.")
    

if __name__ == "__main__":
    main()
        
