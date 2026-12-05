import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

df = pd.read_csv(DATA_PATH)

# stop here if the file does not have the columns we need
missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
if missing:
    sys.exit(f"Validation failed. Missing columns: {missing}")

extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]

print("Validation passed. All expected columns are present.")
print(f"Rows: {df.shape[0]}, columns: {df.shape[1]}")
print(f"Extra columns: {extra}")
print(f"Missing values: {int(df.isna().sum().sum())}")
print(f"Duplicate customer IDs: {int(df['CustomerID'].duplicated().sum())}")
print("Target distribution:")
print(df["ProdTaken"].value_counts().to_string())
