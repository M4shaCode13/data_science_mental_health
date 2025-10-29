import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DF = pd.read_csv('../data.csv')
pd.set_option('display.max_columns', None) 
pd.set_option('display.max_rows', None)

print(DF.head()) #display all columns; give a feel of how the data looks like
print(DF.info()) #number of data points(rows) and columns(features); data type of each feature; number of non-null values

numeric_cols = DF.select_dtypes(include=['int64', 'float64']).columns
print("Numeric columns:", numeric_cols)

#write all rows(data points, feature values) and columns(feature names) to separate text files to analyze better
with open("columns.txt", "w") as f:
    f.write("\n".join(DF.columns))
with open("rows.txt", "w") as f:
    f.write(DF.to_string(index=False))

#calculating the percentages of missing values
with open("null_percentage.txt", "w") as f:
    f.write(str(DF.isnull().sum() / len(DF) * 100))
with open("null_percentage_rows.txt", "w") as f:
    f.write(str(DF.isnull().sum(axis=1) / DF.shape[1] * 100))

print(DF.isnull().sum() / len(DF) * 100) #columns
print(DF.isnull().sum(axis=1) / DF.shape[1] * 100) #rows



