import pandas as pd
import matplotlib.pyplot as plt

def plot_correlation_and_scatter():
    # working with the cleaned data
    df = pd.read_csv('data/cleaned_diabetes.csv')

    correlated_df = df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
    print(correlated_df.corr())

    #two most correlated features 0.53 and 0.39
    df.plot.scatter(x='BMI', y='SkinThickness')
    df.plot.scatter(x='Insulin', y='Glucose')

    plt.show()

if __name__ == "__main__":
    plot_correlation_and_scatter()