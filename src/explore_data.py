import pandas as pd
df=pd.read_csv(
    "dataset/train.csv",
    header=None,
    names=["label","title","description"]
)
print(df.head())
print(df.shape)
print(df.columns)
print(df["label"].value_counts())