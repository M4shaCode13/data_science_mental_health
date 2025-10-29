###Removing rows/columns with missing values more than 30%; Imputing missing values with median/mode; 
##transforming categorical features to lower case and stripping leading/trailing spaces
##Scaling 'What is your age?'
##Find high cardinality features

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


DF = pd.read_csv('../data.csv')
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

### --Removing rows and columns with >30% missing values---

missing_per_column = DF.isnull().sum() / len(DF) * 100
missing_per_row = DF.isnull().sum(axis=1) / DF.shape[1] * 100

DF_cleaned = DF[missing_per_row <= 30].copy()
DF_cleaned = DF_cleaned.loc[:, missing_per_column <= 30].copy()
print(DF_cleaned.info())


#calculating the percentages of missing values after removing rows and columns with >30% missing values
with open("null_percentage.txt", "w") as f:
    f.write(str(DF_cleaned.isnull().sum() / len(DF) * 100))
with open("null_percentage_rows.txt", "w") as f:
    f.write(str(DF_cleaned.isnull().sum(axis=1) / DF_cleaned.shape[1] * 100))


#### ----Imputing missing values with median for numerical columns and mode for categorical columns--

DF_cleaned = DF_cleaned.replace(['', ' ', 'NaN', 'nan'], np.nan) #replacing empty strings with NaN

# Convert dtypes properly
DF_cleaned = DF_cleaned.apply(pd.to_numeric, errors='ignore')

# Fill object (categorical) columns with mode
for col in DF_cleaned.select_dtypes(include='object'):
    mode = DF_cleaned[col].mode(dropna=True)
    if not mode.empty:
        DF_cleaned[col] = DF_cleaned[col].fillna(mode[0])

# Fill numeric columns with median
for col in DF_cleaned.select_dtypes(include=['int64', 'float64']):
    DF_cleaned[col] = DF_cleaned[col].fillna(DF_cleaned[col].median())

### further cleaning/normalizing
DF_cleaned = DF_cleaned.apply(lambda x: x.str.strip().str.lower() if x.dtype == "object" else x) #transfroming to lower case and stripping leading/trailing spaces

scaler = StandardScaler() 
DF_cleaned[['What is your age?']] = scaler.fit_transform(DF_cleaned[['What is your age?']]) #scaling ratio

print("Cleaned data, first stage: ",DF_cleaned.info())
DF_cleaned.to_csv('data_cleaned1.csv', index=False) # saving the intermediate stage of data cleaning 
with open("rows.txt", "w") as f:
    f.write(DF_cleaned.to_string(index=False))

##Finding high cardinality features
cat_features = DF_cleaned.select_dtypes(include='object').columns.to_list()
high_cardinality_features = [col for col in cat_features if DF_cleaned[col].nunique() > 10] #these features have to be handled to reduce dimensionality
DF_cleaned[high_cardinality_features].to_csv("high_card.csv", index=False)

print("First stage of data preprocessing completed. Cleaned data saved to 'data_cleaned1.csv'.")