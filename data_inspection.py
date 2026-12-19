import pandas as pd
from pathlib import Path

# Update this path
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "halden_sample.csv"
df = pd.read_csv(DATA_PATH)

expected_desks = [
    "Credit reporting",
    "Debt collection",
    "Cards",
    "Bank and transfers",
    "Mortgage",
    "Student loan",
    "Vehicle loan",
    "Other lending"
]

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate complaint IDs:", df["complaint_id"].duplicated().sum())

print("\nDesk distribution:")
print(df["desk"].value_counts())

print("\nUnexpected desk labels:")
print(sorted(set(df["desk"].dropna()) - set(expected_desks)))

# Narrative audit
lengths = df["narrative"].fillna("").str.len()

print("\nMedian narrative length:", lengths.median())
print("99th percentile length:", lengths.quantile(0.99))

print(
    "Narratives containing XXXX (%):",
    round(df["narrative"].fillna("").str.contains("XXXX", regex=False).mean() * 100, 2)
)

# Count rows whose first 60 characters appear more than once
prefix = df["narrative"].fillna("").str[:60]
repeated_prefix_rows = prefix.map(prefix.value_counts()).gt(1).sum()

print("Rows with a repeated first-60-character opening:", repeated_prefix_rows)

# Majority-desk baseline
majority_accuracy = df["desk"].value_counts(normalize=True).max()
print("Majority-desk baseline accuracy:", round(majority_accuracy, 4))


from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["desk"]
)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nTraining desk distribution:")
print(train_df["desk"].value_counts())

print("\nTesting desk distribution:")
print(test_df["desk"].value_counts())

print("\nTraining desk proportions:")
print(train_df["desk"].value_counts(normalize=True).round(4))

print("\nTesting desk proportions:")
print(test_df["desk"].value_counts(normalize=True).round(4))