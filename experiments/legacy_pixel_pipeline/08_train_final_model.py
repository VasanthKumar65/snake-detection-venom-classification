"""
08_train_final_model.py
Final model training script for venomous vs non-venomous snake classification.
Uses PCA + texture features and LightGBM with random hyperparameter search.
"""

import os
import joblib
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
import lightgbm as lgb
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import cv2
from skimage.feature import local_binary_pattern
from lightgbm import early_stopping, log_evaluation

# =====================================================
# CONFIG
# =====================================================
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
FEATURES_FLAT_PKL = os.path.join(BASE_DIR, "features_resized_normalized.pkl")
PCA_FEATURES_PKL = os.path.join(BASE_DIR, "features_pca.pkl")
TRAIN_CSV = os.path.join(BASE_DIR, "train_split.csv")
VAL_CSV = os.path.join(BASE_DIR, "val_split.csv")
TEST_CSV = os.path.join(BASE_DIR, "test_split.csv")
OUT_DIR = os.path.join(BASE_DIR, "final_model_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = (128, 128)
CHANNELS = 3
FLAT_DIM = IMG_SIZE[0] * IMG_SIZE[1] * CHANNELS

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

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
    R, G, B = img[...,0], img[...,1], img[...,2]
    rg = R - G
    yb = 0.5*(R + G) - B
    colorfulness = np.sqrt(np.std(rg)**2 + np.std(yb)**2) + 0.3*np.sqrt(np.mean(rg)**2 + np.mean(yb)**2)
    return np.concatenate([lbp, gabor, [grad_mean, grad_std, colorfulness]])

# =====================================================
# Data loading
# =====================================================
print("Loading data...")
flat_data = joblib.load(FEATURES_FLAT_PKL)
pca_data = joblib.load(PCA_FEATURES_PKL)
X_all_flat = np.array(flat_data["X"])
ids_all = list(flat_data["ids"])

X_train_pca, X_val_pca, X_test_pca = pca_data["X_train"], pca_data["X_val"], pca_data["X_test"]
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)

id2idx = {uid: i for i, uid in enumerate(ids_all)}

def build_texture_matrix(df):
    rows = []
    for uid in tqdm(df["uuid_image"], desc="Computing texture features"):
        idx = id2idx[uid]
        rows.append(compute_texture_features(X_all_flat[idx]))
    return np.vstack(rows)

# Compute texture features
print("Computing texture features (train)...")
X_train_tex = build_texture_matrix(train_df)
print("Computing texture features (val)...")
X_val_tex = build_texture_matrix(val_df)
print("Computing texture features (test)...")
X_test_tex = build_texture_matrix(test_df)

# Scale texture features
scaler = StandardScaler().fit(X_train_tex)
X_train_tex_s = scaler.transform(X_train_tex)
X_val_tex_s = scaler.transform(X_val_tex)
X_test_tex_s = scaler.transform(X_test_tex)

# Combine PCA + texture
X_train = np.hstack([X_train_pca, X_train_tex_s])
X_val = np.hstack([X_val_pca, X_val_tex_s])
X_test = np.hstack([X_test_pca, X_test_tex_s])

y_train = train_df["poisonous"].astype(int).values
y_val = val_df["poisonous"].astype(int).values
y_test = test_df["poisonous"].astype(int).values

print(f"Final feature shapes: {X_train.shape} {X_val.shape} {X_test.shape}")

# =====================================================
# Hyperparameter search
# =====================================================
def random_search(X_train, y_train, X_val, y_val, n_trials=25):
    best_score, best_params = -1, None
    for i in range(n_trials):
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "num_threads": 6,
            "learning_rate": np.random.uniform(0.01, 0.2),
            "num_leaves": np.random.randint(16, 256),
            "max_depth": np.random.randint(3, 12),
            "feature_fraction": np.random.uniform(0.5, 1.0),
            "scale_pos_weight": np.random.uniform(0.5, 8.0),
            "seed": RANDOM_SEED
        }

        dtrain = lgb.Dataset(X_train, label=y_train)
        dval = lgb.Dataset(X_val, label=y_val)

        model = lgb.train(
            params,
            dtrain,
            valid_sets=[dval],
            callbacks=[
                early_stopping(stopping_rounds=30),
                log_evaluation(period=50)
            ]
        )

        preds = (model.predict(X_val, num_iteration=model.best_iteration) >= 0.5).astype(int)
        f1 = f1_score(y_val, preds)
        print(f"[Trial {i+1}/{n_trials}] F1 = {f1:.4f} | Params: {params}")

        if f1 > best_score:
            best_score, best_params = f1, params

    print(f"\nBest F1 = {best_score:.4f}")
    return best_params, best_score

# Run search
print("Running hyperparameter search...")
best_params, best_score = random_search(X_train, y_train, X_val, y_val)

# =====================================================
# Train final model on full data
# =====================================================
print("\nRetraining final model...")
X_full = np.vstack([X_train, X_val])
y_full = np.concatenate([y_train, y_val])

dtrain_full = lgb.Dataset(X_full, label=y_full)
final_model = lgb.train(
    best_params,
    dtrain_full,
    num_boost_round=2000,
    valid_sets=[dtrain_full],
    callbacks=[log_evaluation(period=100)]
)

# Save model and scaler
joblib.dump(final_model, os.path.join(OUT_DIR, "best_model_lgbm.pkl"))
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler_texture.joblib"))
print("✅ Model and scaler saved.")

# =====================================================
# Evaluate on test set
# =====================================================
print("\nEvaluating on test set...")
preds = (final_model.predict(X_test, num_iteration=final_model.best_iteration) >= 0.5).astype(int)
f1 = f1_score(y_test, preds)
print(f"Final test F1: {f1:.4f}")
print(classification_report(y_test, preds))
print("Confusion matrix:\n", confusion_matrix(y_test, preds))

pd.DataFrame({
    "test_f1": [f1],
    "best_params": [str(best_params)]
}).to_csv(os.path.join(OUT_DIR, "final_eval.csv"), index=False)

print("\n✅ Training complete! Results saved to:", OUT_DIR)
