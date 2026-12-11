"""
07_fix_features_and_calibrate.py
--------------------------------
Loads PCA + texture features, fixes the feature mismatch, calibrates LightGBM
probabilities using Isotonic Regression (manual calibration).
"""

import os
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# =====================================================
# CONFIG
# =====================================================
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
FEATURES_FLAT_PKL = os.path.join(BASE_DIR, "features_resized_normalized.pkl")
PCA_FEATURES_PKL = os.path.join(BASE_DIR, "features_pca.pkl")
TRAIN_CSV = os.path.join(BASE_DIR, "train_split.csv")
VAL_CSV = os.path.join(BASE_DIR, "val_split.csv")
TEST_CSV = os.path.join(BASE_DIR, "test_split.csv")
MODEL_PATH = os.path.join(BASE_DIR, "final_model_outputs", "best_model_lgbm.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "final_model_outputs", "scaler_texture.joblib")
OUT_PATH = os.path.join(BASE_DIR, "final_model_outputs", "calibrated_model.joblib")

IMG_SIZE = (128, 128)
CHANNELS = 3
np.random.seed(42)

# =====================================================
# Texture feature extraction
# =====================================================
def reconstruct_image(flat_vec):
    arr = (flat_vec * 255.0).astype(np.uint8)
    return arr.reshape((IMG_SIZE[0], IMG_SIZE[1], CHANNELS))

def lbp_histogram(img_gray, P=8, R=1, bins=59):
    lbp = local_binary_pattern(img_gray, P, R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist

def gabor_stats(img_gray):
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    lambdas = [8.0, 16.0]
    feats = []
    for theta in thetas:
        for lam in lambdas:
            k = cv2.getGaborKernel((9, 9), 2.0, theta, lam, 0.5, 0)
            f = cv2.filter2D(img_gray.astype(np.float32), cv2.CV_32F, k)
            feats.append(np.mean(np.abs(f)))
            feats.append(np.std(np.abs(f)))
    return np.array(feats, dtype=np.float32)

def compute_texture_features(flat_vec):
    img = reconstruct_image(flat_vec)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = lbp_histogram(gray)
    gabor = gabor_stats(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    grad_mean, grad_std = np.mean(grad_mag), np.std(grad_mag)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    rg = R - G
    yb = 0.5 * (R + G) - B
    colorfulness = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return np.concatenate([lbp, gabor, [grad_mean, grad_std, colorfulness]])

# =====================================================
# Load data
# =====================================================
print("Loading flattened preprocessed images...")
flat_data = joblib.load(FEATURES_FLAT_PKL)
X_all_flat = np.array(flat_data["X"])
ids_all = list(flat_data["ids"])
id2idx = {uid: i for i, uid in enumerate(ids_all)}
print(f"Flat shape: {X_all_flat.shape}")

print("Loading PCA arrays (existing)...")
pca_data = joblib.load(PCA_FEATURES_PKL)
X_train_pca, X_val_pca, X_test_pca = pca_data["X_train"], pca_data["X_val"], pca_data["X_test"]
print(f"PCA shapes: {X_train_pca.shape} {X_val_pca.shape} {X_test_pca.shape}")

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)

def build_texture_matrix(df):
    feats = []
    for uid in tqdm(df["uuid_image"], desc="texture compute"):
        feats.append(compute_texture_features(X_all_flat[id2idx[uid]]))
    return np.vstack(feats)

print("Computing texture features (train)...")
X_train_tex = build_texture_matrix(train_df)
print("Computing texture features (val)...")
X_val_tex = build_texture_matrix(val_df)
print("Computing texture features (test)...")
X_test_tex = build_texture_matrix(test_df)
print(f"Texture shapes: {X_train_tex.shape} {X_val_tex.shape} {X_test_tex.shape}")

# Scale texture features
scaler = joblib.load(SCALER_PATH)
X_train_tex_s = scaler.transform(X_train_tex)
X_val_tex_s = scaler.transform(X_val_tex)
X_test_tex_s = scaler.transform(X_test_tex)

# Combine PCA + texture
X_train_full = np.hstack([X_train_pca, X_train_tex_s])
X_val_full = np.hstack([X_val_pca, X_val_tex_s])
X_test_full = np.hstack([X_test_pca, X_test_tex_s])
print(f"Final feature shapes (train/val/test): {X_train_full.shape} {X_val_full.shape} {X_test_full.shape}")

# =====================================================
# Load model
# =====================================================
print("Loading final LightGBM model...")
model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully.")

# =====================================================
# Manual Isotonic Regression Calibration
# =====================================================
print("Calibrating probabilities with Isotonic Regression...")
val_preds = np.clip(model.predict(X_val_full), 1e-6, 1 - 1e-6)
val_y = val_df["poisonous"].values

iso_reg = IsotonicRegression(out_of_bounds="clip")
iso_reg.fit(val_preds, val_y)
print("✅ Calibration model fitted.")

# =====================================================
# Threshold tuning
# =====================================================
val_probs_cal = iso_reg.predict(val_preds)
best_thresh, best_f1 = 0.5, -1
for t in np.linspace(0.1, 0.9, 17):
    preds = (val_probs_cal >= t).astype(int)
    f1 = f1_score(val_y, preds)
    if f1 > best_f1:
        best_f1, best_thresh = f1, t
print(f"Optimal threshold = {best_thresh:.2f}, F1 = {best_f1:.4f}")

# =====================================================
# Evaluate on test set
# =====================================================
test_raw = np.clip(model.predict(X_test_full), 1e-6, 1 - 1e-6)
test_probs_cal = iso_reg.predict(test_raw)
test_preds = (test_probs_cal >= best_thresh).astype(int)
y_test = test_df["poisonous"].values

print("\nTest Evaluation:")
print(classification_report(y_test, test_preds))
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))

# =====================================================
# Save calibrated model and components
# =====================================================
joblib.dump({
    "model": model,
    "iso_reg": iso_reg,
    "threshold": best_thresh,
    "scaler": scaler
}, OUT_PATH)
print(f"\n✅ Calibrated model saved successfully to: {OUT_PATH}")
