import pandas as pd
import joblib
import numpy as np

# === CONFIG ===
FEATURES_PKL = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\features_resized_normalized.pkl"
TRAIN_CSV = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\train_split.csv"
VAL_CSV   = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\val_split.csv"
TEST_CSV  = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\test_split.csv"

# === Load features ===
data = joblib.load(FEATURES_PKL)
X_all = data["X"]         # numpy array (41250, 49152)
ids_all = np.array(data["ids"])  # list of image ids

print("Features loaded:", X_all.shape)

# === Load splits ===
train_df = pd.read_csv(TRAIN_CSV)
val_df   = pd.read_csv(VAL_CSV)
test_df  = pd.read_csv(TEST_CSV)

# Helper: build feature matrix from IDs
def build_split_features(df, ids_all, X_all):
    id_to_index = {uid: i for i, uid in enumerate(ids_all)}
    indices = [id_to_index[uid] for uid in df['uuid_image']]
    X = X_all[indices]
    y = df['poisonous'].values
    return X, y

# Build splits
X_train, y_train = build_split_features(train_df, ids_all, X_all)
X_val, y_val     = build_split_features(val_df, ids_all, X_all)
X_test, y_test   = build_split_features(test_df, ids_all, X_all)

print("\nShapes:")
print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

# Save split features
joblib.dump(
    {"X_train": X_train, "y_train": y_train,
     "X_val": X_val, "y_val": y_val,
     "X_test": X_test, "y_test": y_test},
    "features_splits.pkl"
)

print("\n✅ Features for splits saved to features_splits.pkl")
