import pandas as pd

# Read the accident dataset
df = pd.read_csv("dataset/Accidents.csv", low_memory=False)
# Display dataset information
'''
print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

'''

print("\nAccident Severity Count:")
print(df["collision_severity"].value_counts())

print("\nSeverity Value Details:")
print(df["collision_severity"].value_counts(normalize=True) * 100)

print("\nUnique Severity Values:")
print(df["collision_severity"].unique())