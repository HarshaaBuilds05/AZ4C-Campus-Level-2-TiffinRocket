
import pandas as pd

# Load the dataset
df = pd.read_csv("data/reviews.csv")

print("DATASET SHAPE")
print(df.shape)

print("\nCOLUMN INFORMATION")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

# Only labelled reviews
labelled = df.dropna(subset=["theme", "sentiment"])

print("\nLABELLED REVIEWS")
print(len(labelled))

print("\nTHEME DISTRIBUTION")
print(labelled["theme"].value_counts())

print("\nSENTIMENT DISTRIBUTION")
print(labelled["sentiment"].value_counts())

print("\nDATE RANGE")
print(df["date"].min(), "to", df["date"].max())

print("\nDUPLICATE REVIEW IDS")
print(df["review_id"].duplicated().sum())

print("\nSAMPLE CUSTOMER REVIEWS")
print(df[["text", "theme", "sentiment"]].head(10))
