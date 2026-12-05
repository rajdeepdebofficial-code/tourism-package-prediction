import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print("Raw shape:", df.shape)

# index and ID columns carry no information about buying behaviour
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

# 'Fe Male' is a typing error for 'Female'
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

before = len(df)
df = df.drop_duplicates()
print("Repeated rows removed:", before - len(df))
print("Clean shape:", df.shape)

X = df.drop(columns=[TARGET])
y = df[TARGET]

# stratify keeps the share of buyers the same in both sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Train:", Xtrain.shape, "Test:", Xtest.shape)
