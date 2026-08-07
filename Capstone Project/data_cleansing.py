import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 1. Read Data from mysql database
import pandas as pd
import urllib.parse
from sqlalchemy import create_engine

# 1. Database Connection Configuration
DB_USER = "root"
DB_PASSWORD = "mysql@123"
DB_HOST = "localhost"  # or your database host IP
DB_PORT = "3306"
DB_NAME = "agro_fintech"

encoded_password = urllib.parse.quote_plus(DB_PASSWORD)

# 2. Create MySQL Connection Engine using SQLAlchemy
engine_url = f"mysql+pymysql://{DB_USER}:{encoded_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(engine_url)

# 3. Read Tables into Pandas DataFrames
# Read Farmers Data
farmers_df = pd.read_sql_table("farmers_data", con=engine)

# 4. Read Agricultural District Metrics
crop_metrics_df = pd.read_sql_table("agricultural_district_metrics", con=engine)

# 5. Display basic info and first few rows
print("--- Farmers Data ---")
print(farmers_df.head())

print("\n--- Agricultural District Metrics ---")
print(crop_metrics_df.head())

# 6. Inspect Data
print(farmers_df.shape)
print(crop_metrics_df.shape)

# 7. Check Missing Values
farmers_df.isnull().sum()
crop_metrics_df.isnull().sum()

# 8. Drop Duplicate Values
farmers_df = farmers_df.drop_duplicates()
district_df = crop_metrics_df.drop_duplicates()

# Dispose of the database engine connection pool
engine.dispose()

# 9. Merge datasets on State, District, and Crop
df = pd.merge(
    farmers_df, crop_metrics_df, on=["State", "District", "Crop"], how="inner"
)

print(df.isnull().sum())

print(df.columns)

# 9. Handle Missing Values After Merge
numeric_columns = df.select_dtypes(include="number").columns

df[numeric_columns] = df[numeric_columns].fillna(
        df[numeric_columns].median())

cat_columns = df.select_dtypes(include="object").columns

for col in cat_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# 10. Drop Unnecessary Columns
df.drop(columns=["Farmer_ID","Farmer_Name","State","Village","District","Date"],
    inplace=True)

print(df.shape)

# 11. Feaature Engineering
df["Profit"] = (df["Annual_Farm_Income"] - df["Production_Cost"])
df["Profit_Margin"] = (df["Profit"] / df["Production_Cost"])
df["Loan_Income_Ratio"] = (df["Outstanding_Loan"] / df["Annual_Farm_Income"])
df["Yield_per_Acre"] = (df["Yield_Ton"] / df["Crop_Area_Acres"])
df["Price_Gap"] = (df["Market_Price_Per_Ton"] - df["MSP"])
df["Weather_Severity"] = (df["Drought_Index"] + df["Flood_Index"]) / 2
df["Farm_Size"] = pd.cut(df["Land_Size_Acres"],bins=[0,2,5,10,100],
                         labels=["Marginal","Small","Medium","Large"])
df["Income_Category"] = pd.cut(df["Annual_Farm_Income"],bins=[0,300000,700000,2000000],
                               labels=["Low","Medium","High"])
df["Credit_Category"] = pd.cut(df["Credit_Score"],bins=[300,550,700,900],
                               labels=["Poor","Average","Excellent"])

conditions = ((df["Credit_Score"] >= 650) 
              & 
              (df["Previous_Default"] == "No")
              &
              (df["Loan_Income_Ratio"] < 0.60))

df["Loan_Approval"] = conditions.map({True:"Approved",False:"Rejected"})

print(df.shape)
print(df.columns)

df_sample = df.sample(n = 1000000)

# save the updated data
df_sample.to_csv("./data/agro_fintech.csv", index=False)
