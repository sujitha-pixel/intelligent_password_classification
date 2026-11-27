
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# Load feature engineered dataset
data = pd.read_csv(
    "dataset/feature_engineered_password_strength.csv"
)

print("EDA STARTED")
print("Dataset Shape:", data.shape)

# Numerical features
features = [
    "length",
    "special_char_count",
    "num_char_count",
    "upper_char_count",
    "lower_char_count"
]

# Remove invalid rows for analysis
data = data.dropna(subset=features + ["strength"])

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Password Strength Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=data, x="strength")
plt.title("Password Strength Distribution")
plt.xlabel("Password Strength")
plt.ylabel("Number of Passwords")
plt.savefig("screenshots/chart1_class_distribution.png")
plt.close()

# 2. Password Strength Pie Chart
plt.figure(figsize=(7, 7))
data["strength"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Password Strength Percentage")
plt.ylabel("")
plt.savefig("screenshots/chart2_strength_pie.png")
plt.close()

# 3. Password Length Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=data, x="length", bins=30)
plt.title("Password Length Distribution")
plt.xlabel("Password Length")
plt.ylabel("Frequency")
plt.savefig("screenshots/chart3_length_distribution.png")
plt.close()

# 4. Password Length by Strength
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="strength", y="length")
plt.title("Password Length vs Strength")
plt.savefig("screenshots/chart4_length_boxplot.png")
plt.close()

# 5. Special Character Distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=data,
    x="special_char_count",
    hue="strength",
    bins=15,
    element="step"
)
plt.title("Special Character Count Distribution")
plt.savefig("screenshots/chart5_special_characters.png")
plt.close()

# 6. Number Character Distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=data,
    x="num_char_count",
    hue="strength",
    bins=15,
    element="step"
)
plt.title("Number Character Count Distribution")
plt.savefig("screenshots/chart6_number_characters.png")
plt.close()

# 7. Correlation Heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(
    data[features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.savefig("screenshots/chart7_correlation_heatmap.png")
plt.close()

# 8. Feature Importance using Random Forest
encoder = LabelEncoder()
y = encoder.fit_transform(data["strength"])

X = data[features]

# Use a representative sample for preliminary analysis
sample_size = min(100000, len(data))
sample = data.sample(n=sample_size, random_state=42)

X_sample = sample[features]
y_sample = encoder.transform(sample["strength"])

model = RandomForestClassifier(
    n_estimators=30,
    max_depth=8,
    min_samples_split=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_sample, y_sample)

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE:")
print(importance)

plt.figure(figsize=(8, 5))
importance.plot(kind="bar")
plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("screenshots/chart8_feature_importance.png")
plt.close()

# Display statistical summary
print("\nFEATURE SUMMARY:")
print(data[features].describe())

print("\nTOTAL CHARTS CREATED: 8")
print("\nCHARTS SAVED IN SCREENSHOTS FOLDER")
print("\nTASK 4 COMPLETED SUCCESSFULLY!")
