import pandas as pd
import numpy as np
#reading the data
df = pd.read_csv('data/diabetes.csv')

#drop the rows with missing data
df = df.dropna()

# replacing zero value data with mean value of the column
for x in df.index:
    if df.loc[x, 'Glucose'] == 0:
        df.loc[x, 'Glucose'] = df['Glucose'].mean().round(0)
    if df.loc[x, 'BloodPressure'] == 0:
        df.loc[x, 'BloodPressure'] = df['BloodPressure'].mean().round(0)
    if df.loc[x, 'SkinThickness'] == 0:
        df.loc[x, 'SkinThickness'] = df['SkinThickness'].mean().round(0)
    if df.loc[x, 'Insulin'] == 0:
        df.loc[x, 'Insulin'] = df['Insulin'].mean().round(0)
    if df.loc[x, 'BMI'] == 0:
        df.loc[x, 'BMI'] = df['BMI'].mean().round(0)
    if df.loc[x, 'DiabetesPedigreeFunction'] == 0:
        df.loc[x, 'DiabetesPedigreeFunction'] = df['DiabetesPedigreeFunction'].mean()
    if df.loc[x, 'Age'] == 0:
        df.loc[x, 'Age'] = df['Age'].mean().round(0)     

# replacing abnormal data with median value of the column
for x in df.index:
    if df.loc[x, 'Glucose'] > 250 or df.loc[x, 'Glucose'] < 40:
        df.loc[x, 'Glucose'] = df['Glucose'].median()
    if df.loc[x, 'BloodPressure'] > 120 or df.loc[x, 'BloodPressure'] < 40:
        df.loc[x, 'BloodPressure'] = df['BloodPressure'].median()
    if df.loc[x, 'SkinThickness'] > 60 or df.loc[x, 'SkinThickness'] < 5:
        df.loc[x, 'SkinThickness'] = df['SkinThickness'].median()
    if df.loc[x, 'Insulin'] > 600:
        df.loc[x, 'Insulin'] = df['Insulin'].median()
    if df.loc[x, 'BMI'] > 65 or df.loc[x, 'BMI'] < 10:
        df.loc[x, 'BMI'] = df['BMI'].median()
    if df.loc[x, 'DiabetesPedigreeFunction'] > 2.42:
        df.loc[x, 'DiabetesPedigreeFunction'] = df['DiabetesPedigreeFunction'].median()
    if df.loc[x, 'Age'] > 99:
        df.loc[x, 'Age'] = df['Age'].median()                      


#CHECKING THE DATA
check_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
abnormal_values = {
    'Glucose': (40, 250),
    'BloodPressure': (40, 120),
    'SkinThickness': (5, 60),
    'Insulin': (0, 600),
    'BMI': (10, 65),
    'DiabetesPedigreeFunction': (0, 2.42),
    'Age': (21, 99)
}

#abnormal value check
for column, (min_val, max_val) in abnormal_values.items():
    outliers_low = df[df[column] < min_val][column].count()
    outliers_high = df[df[column] > max_val][column].count()

    if outliers_low > 0 or outliers_high > 0:
        print(f"{column}: {outliers_low} values below ({min_val}), {outliers_high} values above ({max_val})")
    else:
        print(f"{column}: No outliers detected.")    

#zero check
for column in check_columns:
    if (df[column] == 0).any():
        print(f"Column {column} still contains 0 values.")
    else:
        print(f"Column {column} has no 0 values.")

#print(df.to_string())    

output_path = 'data/cleaned_diabetes.csv'
df.to_csv(output_path, index=False)
print(f"Cleaned data saved to {output_path}")