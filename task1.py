
import pandas as pd
import os

# Dataset path
file_path = "dataset/password_strength.csv"

# Load dataset
if os.path.exists(file_path):

    data = pd.read_csv(
        file_path,
        encoding="latin-1",
        on_bad_lines="skip"
    )

    print("DATASET LOADED SUCCESSFULLY!")

    print("\nFIRST FIVE RECORDS:")
    print(data.head())

    print("\nDATASET SHAPE:")
    print(data.shape)

    print("\nCOLUMN NAMES:")
    print(data.columns.tolist())

    print("\nDATASET INFORMATION:")
    print(data.info())

    print("\nPASSWORD STRENGTH DISTRIBUTION:")
    print(data["strength"].value_counts())

    print("\nMISSING VALUES:")
    print(data.isnull().sum())
    # Remove missing values
data.dropna(inplace=True)

# Remove duplicate records
data.drop_duplicates(inplace=True)

# Reset index
data.reset_index(drop=True, inplace=True)

# Save cleaned dataset
data.to_csv(
    "dataset/cleaned_password_strength.csv",
    index=False
)

print("\nCLEANED DATASET SHAPE:")
print(data.shape)

print("\nTASK 1 COMPLETED SUCCESSFULLY!")

