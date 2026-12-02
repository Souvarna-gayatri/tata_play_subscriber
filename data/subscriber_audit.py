from pathlib import Path

import numpy as np
import pandas as pd

data_dir = Path(__file__).resolve().parent
df=pd.read_csv(data_dir / 'raw' / 'subscribers.csv')
print("shape of the dataframe: ", df.shape)

print("datatypes for the dataframe: ",df.info())

print("missing values for the dataframe: ", df.isnull().sum())

print("duplicate rows for the dataframe: ", df.duplicated().sum())

print("summary statistics for the dataframe: ", df.describe())

print("number of unique values for the dataframe: ", df.nunique())

invalid_age = df[(df['age'] < 10) | (df['age'] > 100)]

print("number of subscribers having invalid age: ", len(invalid_age))


#cleaning data 
cleaned_sub_df=df.copy()

print("Remove exact duplicate rows (2,400 remain).")
cleaned_sub_df = cleaned_sub_df.drop_duplicates()

print("Standardise city to exactly seven cities: trim spaces, ignore case, and map Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad.")
city_mapping = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
    "New Delhi": "Delhi",
    "Hyd": "Hyderabad"
}
cleaned_sub_df["city"] = cleaned_sub_df["city"].str.strip().str.title().replace(city_mapping)

print("Map auto_renew to Yes / No")
cleaned_sub_df["auto_renew"] = (
    cleaned_sub_df["auto_renew"].str.strip().str.lower()
    .replace({"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
)

print("Turn every age outside 10–100 into a missing value. ")
cleaned_sub_df.loc[(cleaned_sub_df['age'] < 10) | (cleaned_sub_df['age'] > 100), 'age'] = np.nan


cleaned_sub_df.to_csv(data_dir / 'clean' / 'subscribers.csv', index=False)
