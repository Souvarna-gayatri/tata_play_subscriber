from pathlib import Path

import pandas as pd

data_dir = Path(__file__).resolve().parent
df=pd.read_csv(data_dir / 'raw' / 'recharges.csv')
print("shape of the dataframe: ", df.shape)

print("datatypes for the dataframe: ",df.info())

print("missing values for the dataframe: ", df.isnull().sum())

print("duplicate rows for the dataframe: ", df.duplicated().sum())

print("summary statistics for the dataframe: ", df.describe())

print("number of unique values for the dataframe: ", df.nunique())

invalid_rows = df[
    pd.to_numeric(df["amount_inr"], errors="coerce").isna()
   
]
print("number of invalid amount_inr values: ", len(invalid_rows))

print("unique values for the status column: ", df["status"].unique())

print("rows whose subscriber id does not exist in subscribers.csv: ")
subscribers_df = pd.read_csv(data_dir / 'raw' / 'subscribers.csv')
missing_subscriber_rows = df[~df["subscriber_id"].isin(subscribers_df["subscriber_id"])]
print("number of rows with missing subscriber id: ", len(missing_subscriber_rows))
print("rows with missing subscriber id: ")
print(missing_subscriber_rows)

#cleaning data 
cleaned_recharge_df=df.copy()

print("Remove exact duplicate rows, if any.")
cleaned_recharge_df = cleaned_recharge_df.drop_duplicates()
print(cleaned_recharge_df)

print("remove rows whose subscriber does not exist (12,985 remain)")
cleaned_recharge_df = cleaned_recharge_df[cleaned_recharge_df["subscriber_id"].isin(subscribers_df["subscriber_id"])].copy()

print("Lower-case status")
cleaned_recharge_df["status"] = cleaned_recharge_df["status"].str.lower()

print("Convert amount_inr to numbers; where it cannot be converted (text such as INR 498), rebuild it as that subscriber's monthly_recharge_inr")
cleaned_recharge_df["amount_inr"] = pd.to_numeric(cleaned_recharge_df["amount_inr"], errors="coerce")
invalid_amount_rows = cleaned_recharge_df[cleaned_recharge_df["amount_inr"].isna()]
for idx, row in invalid_amount_rows.iterrows():
    subscriber_id = row["subscriber_id"]
    monthly_recharge_inr = subscribers_df.loc[subscribers_df["subscriber_id"] == subscriber_id, "monthly_recharge_inr"].values
    if len(monthly_recharge_inr) > 0:
        cleaned_recharge_df.at[idx, "amount_inr"] = monthly_recharge_inr[0]


print("Parse recharge_date as a date")
cleaned_recharge_df["recharge_date"] = pd.to_datetime(cleaned_recharge_df["recharge_date"], errors="coerce")


cleaned_recharge_df.to_csv(data_dir / 'clean'/ 'recharges.csv', index=False)
