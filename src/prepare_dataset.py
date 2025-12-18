"""
STEP 2: Dataset Preparation
----------------------------
Split parallel data into train/validation/test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split

print("="*60)
print("DATASET PREPARATION")
print("="*60)

# Load parallel data
print("\n[1/3] Loading parallel dataset...")
df = pd.read_csv("../data/parallel_data.csv")
print(f"Total pairs: {len(df):,}")

# Verify columns
print(f"Columns: {list(df.columns)}")
print("\nSample data:")
print(df.head(3))

# Split: 80% train, 10% validation, 10% test
print("\n[2/3] Splitting dataset...")
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"Train set: {len(train_df):,} pairs (80%)")
print(f"Validation set: {len(val_df):,} pairs (10%)")
print(f"Test set: {len(test_df):,} pairs (10%)")

# Save splits
print("\n[3/3] Saving splits...")
train_df.to_csv("../data/train.csv", index=False)
val_df.to_csv("../data/val.csv", index=False)
test_df.to_csv("../data/test.csv", index=False)

print("\n✓ Files saved:")
print("  - ../data/train.csv")
print("  - ../data/val.csv")
print("  - ../data/test.csv")

print("\n" + "="*60)
print("DATASET PREPARATION COMPLETE")
print("="*60)
