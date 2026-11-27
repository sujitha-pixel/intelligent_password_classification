
import pandas as pd
from sklearn.model_selection import train_test_split

# Load feature engineered dataset
data = pd.read_csv(
    "dataset/feature_engineered_password_strength.csv"
)

print("DATA PARTITIONING STARTED")

# Select input features
features = [
    "length",
    "special_char_count",
    "num_char_count",
    "upper_char_count",
    "lower_char_count"
]

# Input and target variables
X = data[features]
y = data["strength"]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\nORIGINAL DATASET:")
print(len(data))

print("\nTRAINING DATASET:")
print(X_train.shape)

print("\nTESTING DATASET:")
print(X_test.shape)

# Check class distribution
print("\nTRAINING CLASS DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING CLASS DISTRIBUTION:")
print(y_test.value_counts())

# Save training and testing datasets
train_data = X_train.copy()
train_data["strength"] = y_train

test_data = X_test.copy()
test_data["strength"] = y_test

train_data.to_csv(
    "dataset/train_data.csv",
    index=False
)

test_data.to_csv(
    "dataset/test_data.csv",
    index=False
)

print("\nTRAINING AND TESTING DATA SAVED")

print("\nTASK 5 COMPLETED SUCCESSFULLY!")
