import pandas as pd
from sklearn.model_selection import train_test_split

# === CONFIG ===
import os
from config import CLEAN_CSV, SPLITS_DIR, TRAIN_CSV, VAL_CSV, TEST_CSV
os.makedirs(SPLITS_DIR, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(CLEAN_CSV)
print("Dataset loaded:", df.shape)

# Check class distribution
print("\nClass distribution:")
print(df['poisonous'].value_counts())

# === Stratified split ===
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, stratify=df['poisonous']
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df['poisonous']
)

print("\nSplit sizes:")
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

print("\nClass distribution per split:")
print("Train:\n", train_df['poisonous'].value_counts())
print("Val:\n", val_df['poisonous'].value_counts())
print("Test:\n", test_df['poisonous'].value_counts())

# === Save splits ===
train_df.to_csv(TRAIN_CSV, index=False)
val_df.to_csv(VAL_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

print("\n✅ Train/Val/Test CSVs saved in data/splits/")
