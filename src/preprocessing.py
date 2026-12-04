import pandas as pd
# Load dataset
df = pd.read_csv(
    "dataset/train.csv",
    header=None,
    names=["label", "title", "description"]
)
# Combine title and description
df["text"] = df["title"] + " " + df["description"]
# Remove unnecessary columns
df = df[["label", "text"]]
# Check missing values
print("Missing values:")
print(df.isnull().sum())
# Remove duplicate records
df = df.drop_duplicates()
print("\nFinal dataset:")
print(df.head())
print("\nDataset shape:", df.shape)