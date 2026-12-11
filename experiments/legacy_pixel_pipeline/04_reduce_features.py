# 04_reduce_features_final.py
import joblib
import numpy as np
from sklearn.decomposition import PCA

# === CONFIG ===
INPUT_FILE = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\features_splits.pkl"
OUTPUT_FILE = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\features_pca.pkl"

N_COMPONENTS = 300   # target reduced dimension
VARIANCE_THRESHOLD = 0.95  # keep at least 95% variance

# Load data
data = joblib.load(INPUT_FILE)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

print(f"Original shapes: {X_train.shape} {X_val.shape} {X_test.shape}")

# PCA with full SVD solver (accurate & deterministic)
pca = PCA(n_components=N_COMPONENTS, svd_solver="auto", random_state=42)

# Fit only on training set
pca.fit(X_train)

# Check variance explained
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
n_components_needed = np.argmax(cumulative_variance >= VARIANCE_THRESHOLD) + 1
print(f"⚡ To preserve {VARIANCE_THRESHOLD*100:.1f}% variance, "
      f"PCA needs {n_components_needed} components")

# If variance requirement is higher than N_COMPONENTS, adjust automatically
if n_components_needed > N_COMPONENTS:
    print(f"🔄 Adjusting PCA components from {N_COMPONENTS} → {n_components_needed}")
    pca = PCA(n_components=n_components_needed, svd_solver="auto", random_state=42)
    pca.fit(X_train)

# Transform splits
X_train_pca = pca.transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)

print(f"\nReduced shapes:")
print(f"Train: {X_train_pca.shape}")
print(f"Val:   {X_val_pca.shape}")
print(f"Test:  {X_test_pca.shape}")

# Save reduced features
joblib.dump({
    "X_train": X_train_pca, "y_train": y_train,
    "X_val": X_val_pca, "y_val": y_val,
    "X_test": X_test_pca, "y_test": y_test,
    "pca": pca
}, OUTPUT_FILE)

print(f"\n✅ PCA-reduced features saved to {OUTPUT_FILE}")
