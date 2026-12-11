"""
06_igwo_train.py
IGWO-based hybrid model training for venomous vs non-venomous snake classification.

Usage:
  (snake_env) python 06_igwo_train.py

Files expected (set paths below):
- features_resized_normalized.pkl   -> {"X": np.array (N, 49152), "ids": [uuid_image,...]}
- features_pca.pkl                  -> {"X_train":..., "X_val":..., "X_test":..., "pca": pca} OR {"X_train":...}
- train_split.csv, val_split.csv, test_split.csv  -> contain 'uuid_image' and 'poisonous'

Output:
- best_model_lgbm.pkl   (LightGBM model saved)
- scaler_texture.joblib (StandardScaler for texture features)
- igwo_results.csv      (validation F1 per iteration / best params)
- final_eval.csv        (test metrics)
"""

import os
import sys
import time
import joblib
import math
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

# ML
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import lightgbm as lgb

# Image/texture
import cv2
from skimage.feature import local_binary_pattern

# ---------------------------
# CONFIG: set your local paths
# ---------------------------
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
FEATURES_FLAT_PKL = os.path.join(BASE_DIR, "features_resized_normalized.pkl")   # contains {"X":..., "ids":...}
PCA_FEATURES_PKL   = os.path.join(BASE_DIR, "features_pca.pkl")                 # contains {"X_train":..., "X_val":..., "X_test":..., "pca":...}
TRAIN_CSV = os.path.join(BASE_DIR, "train_split.csv")
VAL_CSV   = os.path.join(BASE_DIR, "val_split.csv")
TEST_CSV  = os.path.join(BASE_DIR, "test_split.csv")

OUT_DIR = os.path.join(BASE_DIR, "igwo_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# image reshape info (must match what you used when flattening)
IMG_SIZE = (128, 128)    # (H,W)
CHANNELS = 3
FLAT_DIM = IMG_SIZE[0] * IMG_SIZE[1] * CHANNELS

# IGWO hyperparams (tweakable)
POPULATION = 12
ITERATIONS = 25
RANDOM_SEED = 42

# LightGBM training options (some will be tuned by IGWO)
LGB_DEFAULTS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "verbosity": -1,
    "boosting_type": "gbdt",
    "num_threads": 6,   # adjust to your CPU cores
}

# ---------------------------
# Helpers: texture features
# ---------------------------
def reconstruct_image_from_flat(flat_vec):
    """flat_vec is a 1D array of length FLAT_DIM with values 0..1 (float32). Returns uint8 RGB."""
    arr = (flat_vec * 255.0).astype(np.uint8)
    img = arr.reshape((IMG_SIZE[0], IMG_SIZE[1], CHANNELS))
    return img

def lbp_histogram(img_gray, P=8, R=1, bins=59):
    lbp = local_binary_pattern(img_gray, P, R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist

def gabor_responses_stats(img_gray, kernels=None):
    """
    Apply a small set of Gabor kernels and return mean & var of absolute responses.
    kernels: list of (ksize, sigma, theta, lambd, gamma)
    """
    if kernels is None:
        kernels = []
        # produce 4 orientations x 2 frequencies
        thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        lambdas = [8.0, 16.0]  # wavelengths
        for theta in thetas:
            for lam in lambdas:
                k = cv2.getGaborKernel(ksize=(9,9), sigma=2.0, theta=theta, lambd=lam, gamma=0.5, psi=0)
                kernels.append(k)
    feats = []
    for k in kernels:
        f = cv2.filter2D(img_gray.astype(np.float32), cv2.CV_32F, k)
        absf = np.abs(f)
        feats.append(np.mean(absf))
        feats.append(np.std(absf))
    return np.array(feats, dtype=np.float32)

def compute_texture_features_from_flat(flat_vec):
    img = reconstruct_image_from_flat(flat_vec)
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # LBP hist (59 bins)
    lbp_h = lbp_histogram(img_gray, P=8, R=1, bins=59)
    # Gabor stats (4x2 -> 8 kernels * (mean,var) = 16 dims)
    gabor_feats = gabor_responses_stats(img_gray)
    # basic gradient stats
    gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx*gx + gy*gy)
    grad_mean = np.mean(grad_mag)
    grad_std = np.std(grad_mag)
    # colorfulness metric
    img_f = img.astype(np.float32)
    R, G, B = img_f[...,0], img_f[...,1], img_f[...,2]
    rg = R - G
    yb = 0.5*(R + G) - B
    colorfulness = math.sqrt(np.std(rg)**2 + np.std(yb)**2) + 0.3 * math.sqrt(np.mean(rg)**2 + np.mean(yb)**2)
    # concat
    feats = np.concatenate([lbp_h, gabor_feats, np.array([grad_mean, grad_std, colorfulness], dtype=np.float32)])
    return feats

# ---------------------------
# IGWO implementation (simple)
# ---------------------------
class IGWO:
    def __init__(self, fitness_fn, bounds, pop=10, iters=20, seed=42):
        """
        fitness_fn: function(position_vector) -> scalar (higher is better)
        bounds: list of (min, max) for each dimension
        """
        self.fitness_fn = fitness_fn
        self.bounds = np.array(bounds, dtype=np.float32)
        self.dim = len(bounds)
        self.pop = pop
        self.iters = iters
        self.rng = np.random.RandomState(seed)
        # initialize population
        self.population = np.zeros((pop, self.dim), dtype=np.float32)
        for d in range(self.dim):
            lo, hi = self.bounds[d]
            self.population[:, d] = self.rng.uniform(lo, hi, size=pop)
        # placeholders
        self.alpha = None
        self.beta = None
        self.delta = None

    def clip(self, x):
        clipped = np.minimum(np.maximum(x, self.bounds[:,0]), self.bounds[:,1])
        return clipped

    def optimize(self):
        # init fitness
        fitness = np.full(self.pop, -np.inf, dtype=np.float32)
        for i in range(self.pop):
            fitness[i] = self.fitness_fn(self.population[i])
        # set alpha/beta/delta indices
        idx_sorted = np.argsort(-fitness)
        self.alpha = self.population[idx_sorted[0]].copy()
        self.beta  = self.population[idx_sorted[1]].copy()
        self.delta = self.population[idx_sorted[2]].copy()
        alpha_score, beta_score, delta_score = fitness[idx_sorted[0]], fitness[idx_sorted[1]], fitness[idx_sorted[2]]

        history = []
        for t in range(self.iters):
            a = 2.0 * (1 - t / float(self.iters))  # a decreases linearly from 2 to 0
            for i in range(self.pop):
                X = self.population[i].copy()
                # update equations for GWO
                A1 = 2*a*self.rng.rand(self.dim) - a
                C1 = 2*self.rng.rand(self.dim)
                D_alpha = np.abs(C1 * self.alpha - X)
                X1 = self.alpha - A1 * D_alpha

                A2 = 2*a*self.rng.rand(self.dim) - a
                C2 = 2*self.rng.rand(self.dim)
                D_beta = np.abs(C2 * self.beta - X)
                X2 = self.beta - A2 * D_beta

                A3 = 2*a*self.rng.rand(self.dim) - a
                C3 = 2*self.rng.rand(self.dim)
                D_delta = np.abs(C3 * self.delta - X)
                X3 = self.delta - A3 * D_delta

                new_X = (X1 + X2 + X3) / 3.0
                new_X = self.clip(new_X)
                new_fit = self.fitness_fn(new_X)
                # replace if improved
                if new_fit > fitness[i]:
                    fitness[i] = new_fit
                    self.population[i] = new_X

            # update alpha,beta,delta
            idx_sorted = np.argsort(-fitness)
            self.alpha = self.population[idx_sorted[0]].copy()
            self.beta  = self.population[idx_sorted[1]].copy()
            self.delta = self.population[idx_sorted[2]].copy()
            alpha_score, beta_score, delta_score = fitness[idx_sorted[0]], fitness[idx_sorted[1]], fitness[idx_sorted[2]]
            history.append((t, alpha_score))
            print(f"IGWO iter {t+1}/{self.iters} best F1={alpha_score:.4f}")
        return self.alpha, alpha_score, history

# ---------------------------
# Fitness function: trains LightGBM briefly and returns val F1 (positive class)
# ---------------------------
def make_fitness_function(X_train, y_train, X_val, y_val, seed=RANDOM_SEED):
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    def fitness(position):
        """
        position: array with values representing hyperparams in this order:
        [learning_rate, num_leaves, max_depth, feature_fraction, scale_pos_weight]
        All values are floats; we will convert as needed.
        """
        lr = float(position[0])
        num_leaves = int(round(position[1]))
        max_depth = int(round(position[2]))
        feat_frac = float(position[3])
        spw = float(position[4])

        # sanity bounds
        num_leaves = max(8, min(256, num_leaves))
        max_depth = max(1, min(16, max_depth))
        feat_frac = max(0.3, min(1.0, feat_frac))
        lr = max(1e-4, min(1.0, lr))
        spw = max(0.01, min(100.0, spw))

        params = LGB_DEFAULTS.copy()
        params.update({
            "learning_rate": lr,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "feature_fraction": feat_frac,
            "scale_pos_weight": spw,
            "seed": seed,
        })

        # train with early stopping (use small num_boost_round for speed)
        try:
            bst = lgb.train(params, dtrain, num_boost_round=1000,
                            valid_sets=[dval], early_stopping_rounds=30,
                            verbose_eval=False)
            best_ntree = bst.best_iteration or 100
            preds = bst.predict(X_val, num_iteration=best_ntree)
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_val, preds_bin, pos_label=1)
            # small penalty for models that predict trivial solution (e.g. all zeros)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.5
            return float(f1_pos)
        except Exception as e:
            # On failure return very low fitness
            print(" training failed for params:", params, "err:", e)
            return 0.0

    return fitness

# ---------------------------
# Main flow
# ---------------------------
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("Loading required data...")
    # 1) load flattened preprocessed images (to compute textures)
    all_flat = joblib.load(FEATURES_FLAT_PKL)
    X_all_flat = np.array(all_flat["X"])   # shape (N, FLAT_DIM)
    ids_all = list(all_flat["ids"])

    # 2) load PCA features (we will use saved X_train/X_val/X_test arrays or recompute alignment)
    pca_data = joblib.load(PCA_FEATURES_PKL)
    # We expect pca_data to contain X_train/X_val/X_test and possibly pca object
    if all(k in pca_data for k in ("X_train","X_val","X_test")):
        X_train_pca = pca_data["X_train"]
        X_val_pca   = pca_data["X_val"]
        X_test_pca  = pca_data["X_test"]
    else:
        raise RuntimeError("PCA file must contain 'X_train','X_val','X_test' arrays.")

    # 3) load split CSVs to get ordering of samples (uuid_image)
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # maps
    id2idx = {uid: i for i, uid in enumerate(ids_all)}

    def make_texture_matrix(df_subset):
        rows = []
        uids = df_subset['uuid_image'].values
        for uid in tqdm(uids, desc="computing texture feats"):
            if uid not in id2idx:
                raise KeyError(f"uid {uid} not found in flattened features ids")
            idx = id2idx[uid]
            flat = X_all_flat[idx]
            rows.append(compute_texture_features_from_flat(flat))
        return np.vstack(rows)

    print("Computing texture features for train set...")
    X_train_tex = make_texture_matrix(train_df)
    print("Computing texture features for val set...")
    X_val_tex = make_texture_matrix(val_df)
    print("Computing texture features for test set...")
    X_test_tex = make_texture_matrix(test_df)

    # standardize texture features (fit on train only)
    scaler = StandardScaler()
    scaler.fit(X_train_tex)
    X_train_tex_s = scaler.transform(X_train_tex)
    X_val_tex_s   = scaler.transform(X_val_tex)
    X_test_tex_s  = scaler.transform(X_test_tex)

    # concatenate PCA features + texture features
    X_train = np.hstack([X_train_pca, X_train_tex_s])
    X_val   = np.hstack([X_val_pca,   X_val_tex_s])
    X_test  = np.hstack([X_test_pca,  X_test_tex_s])

    y_train = train_df['poisonous'].values.astype(int)
    y_val   = val_df['poisonous'].values.astype(int)
    y_test  = test_df['poisonous'].values.astype(int)

    print("Final feature shapes:", X_train.shape, X_val.shape, X_test.shape)

    # Build fitness function
    fitness_fn = make_fitness_function(X_train, y_train, X_val, y_val, seed=RANDOM_SEED)

    # Search bounds: [lr, num_leaves, max_depth, feature_fraction, scale_pos_weight]
    bounds = [
        (1e-3, 0.5),     # learning_rate
        (16, 256),       # num_leaves
        (2, 16),         # max_depth
        (0.3, 1.0),      # feature_fraction
        (0.2, 10.0)      # scale_pos_weight (class weight)
    ]

    print("Running IGWO optimization...")
    igwo = IGWO(fitness_fn, bounds, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED)
    best_pos, best_score, history = igwo.optimize()

    print("\nIGWO finished. Best validation F1 (venomous):", best_score)
    best_params = {
        "learning_rate": float(best_pos[0]),
        "num_leaves": int(round(best_pos[1])),
        "max_depth": int(round(best_pos[2])),
        "feature_fraction": float(best_pos[3]),
        "scale_pos_weight": float(best_pos[4])
    }
    print("Best params:", best_params)

    # Save IGWO results
    hist_df = pd.DataFrame(history, columns=["iter","best_val_f1"])
    hist_df.to_csv(os.path.join(OUT_DIR, "igwo_history.csv"), index=False)
    pd.Series(best_params).to_csv(os.path.join(OUT_DIR, "igwo_best_params.csv"))

    # Train final model on combined train+val with best params
    print("Retraining final LightGBM on train+val with best params...")
    X_full = np.vstack([X_train, X_val])
    y_full = np.concatenate([y_train, y_val])

    dtrain_full = lgb.Dataset(X_full, label=y_full)
    params_final = LGB_DEFAULTS.copy()
    params_final.update({
        "learning_rate": best_params["learning_rate"],
        "num_leaves": best_params["num_leaves"],
        "max_depth": best_params["max_depth"],
        "feature_fraction": best_params["feature_fraction"],
        "scale_pos_weight": best_params["scale_pos_weight"],
        "seed": RANDOM_SEED,
    })
    from lightgbm import early_stopping, log_evaluation

    callbacks = [early_stopping(stopping_rounds=50), log_evaluation(period=50)]
    
    bst_final = lgb.train(params_final,
                      dtrain_full,
                      num_boost_round=2000,
                      valid_sets=[lgb.Dataset(X_train, label=y_train)],
                      callbacks=callbacks)

    # Evaluate on test
    preds_test = bst_final.predict(X_test, num_iteration=bst_final.best_iteration or None)
    preds_bin = (preds_test >= 0.5).astype(int)
    f1_pos = f1_score(y_test, preds_bin, pos_label=1)
    print("\nFinal test F1 (venomous):", f1_pos)
    print(classification_report(y_test, preds_bin))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds_bin))

    # Save final model & scaler & PCA file references
    joblib.dump(bst_final, os.path.join(OUT_DIR, "best_model_lgbm.pkl"))
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler_texture.joblib"))
    # Save evaluation
    eval_df = pd.DataFrame([{
        "test_f1_venom": f1_pos,
        "test_accuracy": (preds_bin == y_test).mean(),
        "best_params": str(best_params),
        "best_iteration": int(bst_final.best_iteration or -1)
    }])
    eval_df.to_csv(os.path.join(OUT_DIR, "final_eval.csv"), index=False)
    print("\nSaved model and results to:", OUT_DIR)

if __name__ == "__main__":
    main()
