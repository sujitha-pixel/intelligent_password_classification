
import pandas as pd
import string

# Load preprocessed dataset
data = pd.read_csv(
    "dataset/preprocessed_password_strength.csv"
)

print("FEATURE ENGINEERING STARTED")

# Feature 1: Password Length
data["length"] = data["password"].apply(len)

# Feature 2: Special Character Count
data["special_char_count"] = data["password"].apply(
    lambda x: sum(not c.isalnum() for c in x)
)

# Feature 3: Number Character Count
data["num_char_count"] = data["password"].apply(
    lambda x: sum(c.isdigit() for c in x)
)

# Feature 4: Uppercase Character Count
data["upper_char_count"] = data["password"].apply(
    lambda x: sum(c.isupper() for c in x)
)

# Feature 5: Lowercase Character Count
data["lower_char_count"] = data["password"].apply(
    lambda x: sum(c.islower() for c in x)
)

# Display extracted features
print("\nFIRST FIVE FEATURE RECORDS:")
print(data.head())

# Display feature columns
print("\nEXTRACTED FEATURE COLUMNS:")
print(data.columns.tolist())

# Feature summary
print("\nFEATURE STATISTICS:")
print(data[[
    "length",
    "special_char_count",
    "num_char_count",
    "upper_char_count",
    "lower_char_count"
]].describe())

# Save feature engineered dataset
data.to_csv(
    "dataset/feature_engineered_password_strength.csv",
    index=False
)

print("\nFINAL DATASET SHAPE:")
print(data.shape)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
