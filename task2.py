
import pandas as pd
import os

# Load cleaned dataset
file_path = "dataset/cleaned_password_strength.csv"

data = pd.read_csv(file_path, encoding="latin-1")

print("DATA PREPROCESSING STARTED")

# Display initial information
print("\nINITIAL DATASET SHAPE:")
print(data.shape)

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Remove missing values
data.dropna(inplace=True)

# Remove duplicate passwords
data.drop_duplicates(subset=["password"], inplace=True)

# Convert strength labels into standard format
data["strength"] = data["strength"].replace({
    0: "Weak",
    1: "Medium",
    2: "Strong",
    "0": "Weak",
    "1": "Medium",
    "2": "Strong"
})

# Standardize text labels
data["strength"] = data["strength"].astype(str).str.strip().str.capitalize()

# Keep only valid classes
valid_labels = ["Weak", "Medium", "Strong"]

data = data[data["strength"].isin(valid_labels)]

# Reset index
data.reset_index(drop=True, inplace=True)

# Display class distribution
print("\nCLASS DISTRIBUTION:")
print(data["strength"].value_counts())

# Check duplicate records
print("\nDUPLICATE PASSWORDS:")
print(data["password"].duplicated().sum())

# Check missing values again
print("\nFINAL MISSING VALUES:")
print(data.isnull().sum())

# Display final shape
print("\nFINAL DATASET SHAPE:")
print(data.shape)

# Save preprocessed dataset
data.to_csv(
    "dataset/preprocessed_password_strength.csv",
    index=False
)

print("\nTASK 2 COMPLETED SUCCESSFULLY!")
