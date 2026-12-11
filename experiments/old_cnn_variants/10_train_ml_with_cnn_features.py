# 10_train_hybrid_igwo_stacking_mix3.py
"""
Full hybrid training pipeline (IGWO for LGB/XGB/CAT + stacking + final ensemble).
Saves artifacts to cnn_ml_model_output_hybrid_mix3.
"""

import os
import json
import time
import math
import joblib
import random
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter, defaultdict

# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve,
    classification_report, confusion_matrix
)

# boosters
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

# plotting
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

#GPU checks
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

print("🧠 Checking GPU availability...")
try:
    import cupy
    print("✅ CuPy available (GPU Python backend)")
except:
    print("⚠️ CuPy not found (optional)")

try:
    print("LightGBM GPU check:", lgb.basic._LIB.LGBM_GetLastError())
except Exception as e:
    print("LightGBM check failed:", e)

try:
    print("XGBoost GPU available:", xgb.core._has_cuda_support())
except Exception as e:
    print("XGBoost check failed:", e)

try:
    cat_test = CatBoostClassifier(task_type="GPU", devices="0", verbose=False)
    print("CatBoost device type:", cat_test.get_param("task_type"))
except Exception as e:
    print("CatBoost check failed:", e)

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
CNN_FEATURES_DIR = os.path.join(BASE_DIR, "cnn_features")
OUT_DIR = os.path.join(BASE_DIR, "cnn_ml_model_output_hybrid_mix3")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_FEAT = os.path.join(CNN_FEATURES_DIR, "features_cnn_train.pkl")
VAL_FEAT   = os.path.join(CNN_FEATURES_DIR, "features_cnn_val.pkl")
TEST_FEAT  = os.path.join(CNN_FEATURES_DIR, "features_cnn_test.pkl")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# IGWO hyper-search settings (short runs used for fitness)
POPULATION = 3        # keep >=3 (IGWO needs at least 3)
ITERATIONS = 3        # IGWO iterations (increase for heavy training)
EVAL_ROUNDS = 50      # short runs used in IGWO fitness
EARLY_STOPPING = 10

# stacking / final training settings
N_FOLDS = 2
ENSEMBLE_SEEDS = [42, 7, 2025]   # seeds for final base models (we will train one model per seed but here we will train lgb/xgb/cat)
FINAL_NUM_BOOST_ROUND = 100
FINAL_EARLY_STOPPING = 10
FINAL_VAL_SPLIT = 0.10  # internal split for early stopping

# PCA (optional)
PCA_COMPONENTS = None

# ============================================================
# Model defaults (GPU for LGB/XGB, CPU for CatBoost)
# ============================================================

LGB_DEFAULTS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "verbosity": -1,
    "num_threads": 6,
    "device": "gpu",           # LightGBM on GPU
    "gpu_platform_id": 0,
    "gpu_device_id": 0,
}

XGB_DEFAULTS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",     # GPU-compatible
    "device": "cuda",          # XGBoost on GPU
    "verbosity": 0,
}

CAT_DEFAULTS = {
    "loss_function": "Logloss",
    "task_type": "CPU",        # CatBoost on CPU for stability
    "thread_count": -1,        # use all CPU cores
    "verbose": False,
}

# ============================================================
# GPU verification prints
# ============================================================
print("\n🔍 Checking which models are configured for GPU...")

try:
    import torch
    if torch.cuda.is_available():
        print(f"🚀 CUDA device detected: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ Torch does not detect a CUDA device")
except Exception:
    print("⚠️ Torch not installed for CUDA check")

if LGB_DEFAULTS.get("device", "").lower() == "gpu":
    print("✅ LightGBM will use GPU")
else:
    print("⚠️ LightGBM is on CPU")

if XGB_DEFAULTS.get("device", "").lower() == "cuda":
    print("✅ XGBoost will use GPU")
else:
    print("⚠️ XGBoost is on CPU")

if CAT_DEFAULTS.get("task_type", "").upper() == "GPU":
    print("✅ CatBoost will use GPU")
else:
    print("⚠️ CatBoost is on CPU")

print("--------------------------------------------------------\n")

# ---------------- utilities ----------------
def safe_load_pkl(path):
    data = joblib.load(path)
    if isinstance(data, dict):
        X = data.get("X", None)
        ids = data.get("ids", None)
        y = data.get("y", None)
        if X is None:
            return data, None, None
        return X, ids, y
    return data, None, None

def save_json(payload, p):
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)

# ---------------- load features ----------------
print("Loading CNN features...")

# Load feature data
X_train, ids_train, y_train = safe_load_pkl(TRAIN_FEAT)
X_val, ids_val, y_val     = safe_load_pkl(VAL_FEAT)
X_test, ids_test, y_test  = safe_load_pkl(TEST_FEAT)

import numpy as np

# ⚙️ For quick test run (balanced random sampling)
np.random.seed(42)

def balanced_sample(X, y, n=1000):
    classes = np.unique(y)
    idxs = []
    for c in classes:
        c_idx = np.where(y == c)[0]
        c_take = min(len(c_idx), n // len(classes))
        idxs.extend(np.random.choice(c_idx, c_take, replace=False))
    idxs = np.array(idxs)
    return X[idxs], y[idxs]

X_train, y_train = balanced_sample(X_train, y_train, n=1000)
X_val, y_val     = balanced_sample(X_val, y_val, n=300)
X_test, y_test   = balanced_sample(X_test, y_test, n=300)


if y_train is None or y_val is None or y_test is None:
    raise RuntimeError("Train/Val/Test feature pickles must include 'y' arrays.")

X_train = np.asarray(X_train, dtype=np.float32)
X_val   = np.asarray(X_val, dtype=np.float32)
X_test  = np.asarray(X_test, dtype=np.float32)

y_train = np.asarray(y_train, dtype=int)
y_val   = np.asarray(y_val, dtype=int)
y_test  = np.asarray(y_test, dtype=int)

print("Shapes:")
print(" X_train:", X_train.shape, "y_train:", y_train.shape)
print(" X_val:  ", X_val.shape, "y_val:  ", y_val.shape)
print(" X_test: ", X_test.shape, "y_test: ", y_test.shape)

# ---------------- preprocess: scale + optional PCA ----------------
print("\nFitting StandardScaler on train features...")
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

scaler_path = os.path.join(OUT_DIR, "scaler_cnn_hybrid_mix3.joblib")
joblib.dump(scaler, scaler_path)
print("Saved scaler:", scaler_path)

if PCA_COMPONENTS and (PCA_COMPONENTS > 0) and (PCA_COMPONENTS < X_train_s.shape[1]):
    print(f"Fitting PCA (n_components={PCA_COMPONENTS}) ...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_SEED)
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p   = pca.transform(X_val_s)
    X_test_p  = pca.transform(X_test_s)
    pca_path = os.path.join(OUT_DIR, f"pca_cnn_{PCA_COMPONENTS}_mix3.joblib")
    joblib.dump(pca, pca_path)
    print("Saved PCA:", pca_path)
else:
    pca = None
    X_train_p, X_val_p, X_test_p = X_train_s, X_val_s, X_test_s

print("Final feature shapes:", X_train_p.shape, X_val_p.shape, X_test_p.shape)

# ---------------- IGWO optimizer ----------------
class IGWO:
    def __init__(self, fitness_fn, bounds, pop=12, iters=20, seed=42):
        if pop < 3:
            raise ValueError("IGWO requires population >= 3")
        self.fitness_fn = fitness_fn
        self.bounds = np.array(bounds, dtype=float)
        self.dim = len(bounds)
        self.pop = pop
        self.iters = iters
        self.rng = np.random.RandomState(seed)
        self.population = np.zeros((pop, self.dim), dtype=float)
        for d in range(self.dim):
            lo, hi = self.bounds[d]
            self.population[:, d] = self.rng.uniform(lo, hi, size=pop)
        self.fitness = np.full(pop, -np.inf, dtype=float)

    def clip(self, x):
        return np.minimum(np.maximum(x, self.bounds[:,0]), self.bounds[:,1])

    def optimize(self):
        # evaluate initial population
        for i in range(self.pop):
            try:
                self.fitness[i] = float(self.fitness_fn(self.population[i]))
            except Exception:
                self.fitness[i] = -np.inf
        # sort
        idx = np.argsort(-self.fitness)
        # ensure we have at least 3 distinct members - if not, handle gracefully
        if idx.size < 3:
            raise RuntimeError("IGWO: insufficient valid population")
        alpha = self.population[idx[0]].copy()
        beta  = self.population[idx[1]].copy()
        delta = self.population[idx[2]].copy()
        history = []
        for t in range(self.iters):
            a = 2.0 * (1 - t / float(self.iters))
            for i in range(self.pop):
                X = self.population[i].copy()
                X_temp = np.zeros_like(X)
                for k, leader in enumerate([alpha, beta, delta]):
                    A = 2*a*self.rng.rand(self.dim) - a
                    C = 2*self.rng.rand(self.dim)
                    D = np.abs(C * leader - X)
                    Xi = leader - A * D
                    X_temp += Xi
                new_X = X_temp / 3.0
                new_X = self.clip(new_X)
                try:
                    new_fit = float(self.fitness_fn(new_X))
                except Exception:
                    new_fit = -np.inf
                if new_fit > self.fitness[i]:
                    self.fitness[i] = new_fit
                    self.population[i] = new_X
            idx = np.argsort(-self.fitness)
            alpha = self.population[idx[0]].copy()
            beta  = self.population[idx[1]].copy()
            delta = self.population[idx[2]].copy()
            alpha_score = self.fitness[idx[0]]
            history.append((t, float(alpha_score)))
            print(f"IGWO iter {t+1}/{self.iters} best F1={alpha_score:.4f}")
        return alpha, float(alpha_score), history

# ---------------- Fitness functions for each booster ----------------
print("\nBuilding IGWO fitness functions (short LightGBM, XGBoost, CatBoost runs)...")

def make_fitness_lgb(X_tr, y_tr, X_v, y_v, seed=RANDOM_SEED):
    def fitness(pos):
        try:
            lr = float(pos[0])
            num_leaves = int(round(pos[1]))
            max_depth = int(round(pos[2]))
            feat_frac = float(pos[3])
            spw = float(pos[4])

            num_leaves = max(2, min(1024, num_leaves))
            max_depth = max(1, min(16, max_depth))
            feat_frac = max(0.1, min(1.0, feat_frac))
            lr = max(1e-5, min(1.0, lr))
            spw = max(0.01, min(100.0, spw))

            params = LGB_DEFAULTS.copy()
            params.update({
                "learning_rate": lr,
                "num_leaves": num_leaves,
                "max_depth": max_depth,
                "feature_fraction": feat_frac,
                "scale_pos_weight": spw,
                "seed": int(seed),
            })

            dtrain = lgb.Dataset(X_tr, label=y_tr)
            dval = lgb.Dataset(X_v, label=y_v, reference=dtrain)
            evals_result = {}
            bst = lgb.train(
                params,
                dtrain,
                num_boost_round=EVAL_ROUNDS,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING)]
            )
            best_it = int(getattr(bst, "best_iteration", 0) or 0) or EVAL_ROUNDS
            preds = bst.predict(X_v, num_iteration=best_it)
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception as e:
            # print("LGB fitness error:", e)
            return 0.0
    return fitness

def make_fitness_xgb(X_tr, y_tr, X_v, y_v, seed=RANDOM_SEED):
    def fitness(pos):
        try:
            lr = float(pos[0])
            max_depth = int(round(pos[1]))
            colsample = float(pos[2])
            subsample = float(pos[3])
            scale_pos_weight = float(pos[4])

            max_depth = max(1, min(16, max_depth))
            colsample = max(0.1, min(1.0, colsample))
            subsample = max(0.1, min(1.0, subsample))
            lr = max(1e-5, min(1.0, lr))
            scale_pos_weight = max(0.01, min(100.0, scale_pos_weight))

            params = {
                "eta": lr,
                "max_depth": max_depth,
                "colsample_bytree": colsample,
                "subsample": subsample,
                "scale_pos_weight": scale_pos_weight,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "verbosity": 0,
            }
            dtrain = xgb.DMatrix(X_tr, label=y_tr)
            dval = xgb.DMatrix(X_v, label=y_v)
            evals_res = {}
            bst = xgb.train(params, dtrain, num_boost_round=EVAL_ROUNDS, evals=[(dval, "valid")], early_stopping_rounds=EARLY_STOPPING, verbose_eval=False)
            best_it = int(getattr(bst, "best_iteration", 0) or 0) or EVAL_ROUNDS
            preds = bst.predict(dval, iteration_range=(0, best_it))
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception:
            return 0.0
    return fitness

def make_fitness_cat(X_tr, y_tr, X_v, y_v, seed=RANDOM_SEED):
    def fitness(pos):
        try:
            lr = float(pos[0])
            depth = int(round(pos[1]))
            l2 = float(pos[2])
            bagging_temp = float(pos[3])
            scale_pos_weight = float(pos[4])

            depth = max(1, min(16, depth))
            lr = max(1e-5, min(1.0, lr))
            l2 = max(0.0, min(10.0, l2))
            bagging_temp = max(0.0, min(1.0, bagging_temp))
            scale_pos_weight = max(0.01, min(100.0, scale_pos_weight))

            params = CAT_DEFAULTS.copy()
            params.update({
                "learning_rate": lr,
                "depth": depth,
                "l2_leaf_reg": l2,
                "bagging_temperature": bagging_temp,
                "class_weights": None,
                "random_seed": int(seed),
                "verbose": False,
            })
            model = CatBoostClassifier(**params)
            model.fit(X_tr, y_tr, eval_set=(X_v, y_v), early_stopping_rounds=EARLY_STOPPING, verbose=False)
            best_it = int(getattr(model, "get_best_iteration", lambda: 0)() or 0) or EVAL_ROUNDS
            preds = model.predict_proba(X_v)[:, 1]
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception:
            return 0.0
    return fitness

# ---------------- Run IGWO for each booster (short runs) ----------------
print("\nRunning IGWO hyperparameter optimization for LGB/XGB/CAT (this can take long)...")

# LGB bounds: lr, num_leaves, max_depth, feature_fraction, scale_pos_weight
bounds_lgb = [
    (1e-4, 0.3),   # lr
    (2, 512),      # num_leaves (min 2)
    (1, 16),       # max_depth
    (0.2, 1.0),    # feature_fraction
    (0.1, 8.0)     # scale_pos_weight
]

# XGB bounds: lr, max_depth, colsample, subsample, scale_pos_weight
bounds_xgb = [
    (1e-4, 0.3),   # lr
    (1, 16),       # max_depth
    (0.2, 1.0),    # colsample_bytree
    (0.2, 1.0),    # subsample
    (0.1, 8.0)     # scale_pos_weight
]

# CAT bounds: lr, depth, l2, bagging_temperature, scale_pos_weight
bounds_cat = [
    (1e-4, 0.3),   # lr
    (1, 16),       # depth
    (0.0, 10.0),   # l2_leaf_reg
    (0.0, 1.0),    # bagging_temperature
    (0.1, 8.0)     # scale_pos_weight (not directly used but keep)
]

# use short data (we'll use full train/val below) - using X_train_p and X_val_p
fitness_lgb = make_fitness_lgb(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)
fitness_xgb = make_fitness_xgb(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)
fitness_cat = make_fitness_cat(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)

igwo_lgb = IGWO(fitness_lgb, bounds_lgb, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED)
best_pos_lgb, best_score_lgb, hist_lgb = igwo_lgb.optimize()
print("LGB IGWO done. Best F1:", best_score_lgb)

igwo_xgb = IGWO(fitness_xgb, bounds_xgb, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED+1)
best_pos_xgb, best_score_xgb, hist_xgb = igwo_xgb.optimize()
print("XGB IGWO done. Best F1:", best_score_xgb)

igwo_cat = IGWO(fitness_cat, bounds_cat, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED+2)
best_pos_cat, best_score_cat, hist_cat = igwo_cat.optimize()
print("CAT IGWO done. Best F1:", best_score_cat)

# Save IGWO summaries
save_json({
    "lgb_best_pos": best_pos_lgb.tolist(), "lgb_best_f1": best_score_lgb,
    "xgb_best_pos": best_pos_xgb.tolist(), "xgb_best_f1": best_score_xgb,
    "cat_best_pos": best_pos_cat.tolist(), "cat_best_f1": best_score_cat,
}, os.path.join(OUT_DIR, "igwo_best_params_mix3.json"))

# ---------------- Stacking: out-of-fold predictions (LightGBM OOF generation) ----------------
print("\nStarting stacking (out-of-fold predictions) with K-fold =", N_FOLDS)

X_comb = np.vstack([X_train_p, X_val_p])
y_comb = np.concatenate([y_train, y_val])
n_comb = X_comb.shape[0]

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
oof_single = np.zeros(n_comb, dtype=float)
fold_models = []
evals_results_per_fold = []

fold_idx = 0
for train_idx, valid_idx in skf.split(X_comb, y_comb):
    fold_idx += 1
    print(f"\nFold {fold_idx}/{N_FOLDS} (OOF generation)")
    X_tr = X_comb[train_idx]; y_tr = y_comb[train_idx]
    X_val_fold = X_comb[valid_idx]; y_val_fold = y_comb[valid_idx]

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dvalid = lgb.Dataset(X_val_fold, label=y_val_fold, reference=dtrain)

    params = LGB_DEFAULTS.copy()
    # use the IGWO-tuned lgb params (map best_pos_lgb)
    params.update({
        "learning_rate": float(best_pos_lgb[0]),
        "num_leaves": int(round(best_pos_lgb[1])),
        "max_depth": int(round(best_pos_lgb[2])),
        "feature_fraction": float(best_pos_lgb[3]),
        "scale_pos_weight": float(best_pos_lgb[4]),
        "seed": RANDOM_SEED + fold_idx
    })

    evals_result = {}
    callbacks = [
        lgb.record_evaluation(evals_result),
        lgb.early_stopping(stopping_rounds=EARLY_STOPPING),
    ]

    bst = lgb.train(
        params,
        dtrain,
        num_boost_round=EVAL_ROUNDS*2,
        valid_sets=[dtrain, dvalid],
        valid_names=["train", "valid"],
        callbacks=callbacks
    )

    preds_val_fold = bst.predict(X_val_fold, num_iteration=bst.best_iteration or None)
    oof_single[valid_idx] = preds_val_fold

    fold_models.append(bst)
    evals_results_per_fold.append(evals_result)

# Meta training
X_meta = oof_single.reshape(-1, 1)
y_meta = y_comb.copy()

print("\nTraining meta-learner (LogisticRegression) on OOF predictions...")
meta_clf = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=RANDOM_SEED)
meta_clf.fit(X_meta, y_meta)

joblib.dump(meta_clf, os.path.join(OUT_DIR, "meta_logistic_oof_mix3.joblib"))
joblib.dump(fold_models, os.path.join(OUT_DIR, "fold_base_models_oof_mix3.joblib"))
print("Saved OOF fold models and meta-learner.")

# ---------------- Train final ensemble base models (LGB, XGB, CAT) ----------------
print("\nTraining final base models on combined train+val (LightGBM, XGBoost, CatBoost) - one model each")

final_models = {}
final_evals = {}

# Combined train+val
X_full = np.vstack([X_train_p, X_val_p])
y_full = np.concatenate([y_train, y_val])

# -- LightGBM final
print("\nTraining final LightGBM model...")
params_lgb = LGB_DEFAULTS.copy()
params_lgb.update({
    "learning_rate": float(best_pos_lgb[0]),
    "num_leaves": int(round(best_pos_lgb[1])),
    "max_depth": int(round(best_pos_lgb[2])),
    "feature_fraction": float(best_pos_lgb[3]),
    "scale_pos_weight": float(best_pos_lgb[4]),
    "lambda_l1": 0.1,
    "lambda_l2": 0.2,
    "min_child_weight": 5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": int(ENSEMBLE_SEEDS[0])
})
dtrain_full = lgb.Dataset(X_full, label=y_full)
# internal split
X_tr_full, X_val_full_internal, y_tr_full, y_val_full_internal = train_test_split(
    X_full, y_full, test_size=FINAL_VAL_SPLIT, random_state=ENSEMBLE_SEEDS[0], stratify=y_full
)
dtrain_ff = lgb.Dataset(X_tr_full, label=y_tr_full)
dval_ff = lgb.Dataset(X_val_full_internal, label=y_val_full_internal, reference=dtrain_ff)

evals_result_lgb = {}
callbacks = [lgb.record_evaluation(evals_result_lgb), lgb.early_stopping(stopping_rounds=FINAL_EARLY_STOPPING)]
bst_final_lgb = lgb.train(
    params_lgb,
    dtrain_ff,
    num_boost_round=FINAL_NUM_BOOST_ROUND,
    valid_sets=[dtrain_ff, dval_ff],
    valid_names=["train", "valid"],
    callbacks=callbacks
)
lgb_model_path = os.path.join(OUT_DIR, "lgb_final_mix3_seed_{}.pkl".format(ENSEMBLE_SEEDS[0]))
joblib.dump(bst_final_lgb, lgb_model_path)
final_models["lgb"] = {"model": bst_final_lgb, "path": lgb_model_path}
final_evals["lgb"] = evals_result_lgb
print("Saved final LightGBM model:", lgb_model_path)

# -- XGBoost final
print("\nTraining final XGBoost model...")
# map best_pos_xgb: [lr, max_depth, colsample, subsample, scale_pos_weight]
params_xgb = {
    "eta": float(best_pos_xgb[0]),
    "max_depth": int(round(best_pos_xgb[1])),
    "colsample_bytree": float(best_pos_xgb[2]),
    "subsample": float(best_pos_xgb[3]),
    "scale_pos_weight": float(best_pos_xgb[4]),
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "verbosity": 0
}
dtrain_xgb = xgb.DMatrix(X_tr_full, label=y_tr_full)
dval_xgb = xgb.DMatrix(X_val_full_internal, label=y_val_full_internal)
evals_result_xgb = {}
watchlist = [(dtrain_xgb, "train"), (dval_xgb, "valid")]
bst_final_xgb = xgb.train(params_xgb, dtrain_xgb, num_boost_round=FINAL_NUM_BOOST_ROUND, evals=watchlist, early_stopping_rounds=FINAL_EARLY_STOPPING, verbose_eval=200)
# save xgb booster
xgb_model_path = os.path.join(OUT_DIR, "xgb_final_mix3_seed_{}.model".format(ENSEMBLE_SEEDS[1]))
bst_final_xgb.save_model(xgb_model_path)
final_models["xgb"] = {"model": bst_final_xgb, "path": xgb_model_path}
# try to collect evals from the booster (train returns history via callbacks but we saved anyway)
final_evals["xgb"] = {"best_iteration": getattr(bst_final_xgb, "best_iteration", None)}
print("Saved final XGBoost model:", xgb_model_path)

# -- CatBoost final
print("\nTraining final CatBoost model...")
params_cat = CAT_DEFAULTS.copy()
params_cat.update({
    "learning_rate": float(best_pos_cat[0]),
    "depth": int(round(best_pos_cat[1])),
    "l2_leaf_reg": float(best_pos_cat[2]),
    "bagging_temperature": float(best_pos_cat[3]),
    "random_seed": int(ENSEMBLE_SEEDS[2]),
    "verbose": False
})
cat_model = CatBoostClassifier(**params_cat)
pool_train = Pool(X_tr_full, y_tr_full)
pool_val = Pool(X_val_full_internal, y_val_full_internal)
cat_model.fit(pool_train, eval_set=pool_val, early_stopping_rounds=FINAL_EARLY_STOPPING, verbose=False)
cat_model_path = os.path.join(OUT_DIR, "cat_final_mix3_seed_{}.cbm".format(ENSEMBLE_SEEDS[2]))
cat_model.save_model(cat_model_path)
final_models["cat"] = {"model": cat_model, "path": cat_model_path}
final_evals["cat"] = cat_model.get_evals_result() if hasattr(cat_model, "get_evals_result") else {}
print("Saved final CatBoost model:", cat_model_path)

# ---------------- Plotting per-iteration curves (loss & accuracy) ----------------
print("\nPlotting per-iteration loss & accuracy curves for each final base model...")

# LGB curves
try:
    lgb_tr_loss = final_evals["lgb"].get("train", {}).get("binary_logloss", [])
    lgb_va_loss = final_evals["lgb"].get("valid", {}).get("binary_logloss", [])
    if lgb_tr_loss and lgb_va_loss:
        plt.figure(figsize=(8,4))
        plt.plot(lgb_tr_loss, label="LGB train loss")
        plt.plot(lgb_va_loss, label="LGB val loss")
        plt.xlabel("Iteration"); plt.ylabel("Binary Log Loss")
        plt.title("LightGBM: loss per iteration")
        plt.legend(); plt.grid(True)
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "lgb_loss_curve_mix3.png"), dpi=150); plt.close()
except Exception:
    pass

# For LGB accuracy per iteration we can compute using stored evals if present -- else compute using predictions per iteration
def get_lgb_preds_per_iter(bst, X):
    # returns list of arrays of probabilities [iter1, iter2, ... up to best_it]
    best_it = int(getattr(bst, "best_iteration", 0) or 0) or (len(final_evals["lgb"].get("train", {}).get("binary_logloss", [])) or 1)
    preds_list = []
    for itr in range(1, best_it+1):
        preds = bst.predict(X, num_iteration=itr)
        preds_list.append(preds)
    return preds_list

# XGB eval curves via booster.history if available
def get_xgb_eval_history(bst):
    # try to read the evaluation history available as bst.attributes or via training callback; fallback None
    # xgboost's xgb.train returns a Booster but history isn't always attached; we can re-run predictions per iteration.
    return {}  # we compute losses by predicting per iter below

# Compute per-iteration accuracy & loss for each model on validation
print("Computing per-iteration accuracy & loss for each model (validation) to plot...")

max_iter_est = 0
per_iter_stats = defaultdict(dict)  # per_iter_stats['lgb']['acc'] = list

# LGB per-iter preds (val)
try:
    lgb_preds_iters_val = get_lgb_preds_per_iter(bst_final_lgb, X_val_p)
    max_iter_est = max(max_iter_est, len(lgb_preds_iters_val))
    lgb_accs = []
    lgb_losses = []
    for preds in lgb_preds_iters_val:
        preds_bin = (preds >= 0.5).astype(int)
        lgb_accs.append(accuracy_score(y_val, preds_bin))
        # logloss
        eps = 1e-15
        probs = np.clip(preds, eps, 1-eps)
        lgb_losses.append(-np.mean(y_val*np.log(probs) + (1-y_val)*np.log(1-probs)))
    per_iter_stats['lgb']['acc'] = lgb_accs
    per_iter_stats['lgb']['loss'] = lgb_losses
    # save plots
    plt.figure(figsize=(8,4))
    plt.plot(lgb_accs, label="LGB val accuracy per iter")
    plt.xlabel("Iteration"); plt.ylabel("Accuracy")
    plt.title("LightGBM: Validation Accuracy per iteration")
    plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "lgb_val_acc_per_iter_mix3.png"), dpi=150); plt.close()
except Exception:
    pass

# XGB per-iteration (use booster.predict with ntree_limit)
try:
    bst_xgb = bst_final_xgb
    n_xgb = int(getattr(bst_xgb, "best_iteration", 0) or 0) or 1
    xgb_accs = []
    xgb_losses = []
    for itr in range(1, n_xgb+1):
        preds = bst_xgb.predict(dval_xgb, iteration_range=(0, itr))
        preds_bin = (preds >= 0.5).astype(int)
        xgb_accs.append(accuracy_score(y_val, preds_bin))
        eps = 1e-15
        probs = np.clip(preds, eps, 1-eps)
        xgb_losses.append(-np.mean(y_val*np.log(probs) + (1-y_val)*np.log(1-probs)))
    per_iter_stats['xgb']['acc'] = xgb_accs
    per_iter_stats['xgb']['loss'] = xgb_losses
    max_iter_est = max(max_iter_est, len(xgb_accs))
    plt.figure(figsize=(8,4))
    plt.plot(xgb_accs, label="XGB val accuracy per iter")
    plt.xlabel("Iteration"); plt.ylabel("Accuracy")
    plt.title("XGBoost: Validation Accuracy per iteration")
    plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "xgb_val_acc_per_iter_mix3.png"), dpi=150); plt.close()
except Exception:
    pass

# CatBoost per-iteration
try:
    cat_mod = cat_model
    # CatBoost provides get_evals_result for losses; but we'll sample predictions via ntree_end
    best_it_cat = int(getattr(cat_mod, "tree_count_", 0) or cat_mod.get_best_iteration() if hasattr(cat_mod, "get_best_iteration") else 0) or 1
    cat_accs = []
    cat_losses = []
    for itr in range(1, best_it_cat+1):
        preds = cat_mod.predict_proba(X_val_p, ntree_end=itr)[:, 1]
        preds_bin = (preds >= 0.5).astype(int)
        cat_accs.append(accuracy_score(y_val, preds_bin))
        eps = 1e-15
        probs = np.clip(preds, eps, 1-eps)
        cat_losses.append(-np.mean(y_val*np.log(probs) + (1-y_val)*np.log(1-probs)))
    per_iter_stats['cat']['acc'] = cat_accs
    per_iter_stats['cat']['loss'] = cat_losses
    max_iter_est = max(max_iter_est, len(cat_accs))
    plt.figure(figsize=(8,4))
    plt.plot(cat_accs, label="Cat val accuracy per iter")
    plt.xlabel("Iteration"); plt.ylabel("Accuracy")
    plt.title("CatBoost: Validation Accuracy per iteration")
    plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "cat_val_acc_per_iter_mix3.png"), dpi=150); plt.close()
except Exception:
    pass

# ---------------- Ensemble accuracy vs iteration plot ----------------
print("Computing ensemble (avg prob) accuracy vs iteration (validation & test)...")

# Build per-model per-iteration probability matrices for val & test up to max_iter_est
# For missing iterations for a model, reuse its final predictions (pad with last)
def get_probs_matrix_for_model(name, max_iters):
    probs_val = []
    probs_test = []
    if name == 'lgb':
        preds_list_val = get_lgb_preds_per_iter(bst_final_lgb, X_val_p)
        preds_list_test = get_lgb_preds_per_iter(bst_final_lgb, X_test_p)
        # pad
        last_val = preds_list_val[-1]
        last_test = preds_list_test[-1]
        while len(preds_list_val) < max_iters:
            preds_list_val.append(last_val)
            preds_list_test.append(last_test)
        return np.vstack(preds_list_val[:max_iters]), np.vstack(preds_list_test[:max_iters])
    if name == 'xgb':
        # xgb booster
        arr_val = []
        arr_test = []
        for itr in range(1, max_iters+1):
            try:
                pv = bst_final_xgb.predict(xgb.DMatrix(X_val_p), iteration_range=(0, itr))
                pt = bst_final_xgb.predict(xgb.DMatrix(X_test_p), iteration_range=(0, itr))
            except Exception:
                # fallback: use best iteration
                pv = bst_final_xgb.predict(xgb.DMatrix(X_val_p), iteration_range=(0, bst_final_xgb.best_iteration or 1))
                pt = bst_final_xgb.predict(xgb.DMatrix(X_test_p), iteration_range=(0, bst_final_xgb.best_iteration or 1))
            arr_val.append(pv)
            arr_test.append(pt)
        return np.vstack(arr_val[:max_iters]), np.vstack(arr_test[:max_iters])
    if name == 'cat':
        arr_val = []
        arr_test = []
        # cat_mod may have tree_count_
        biter = int(getattr(cat_model, "get_best_iteration", lambda: 1)() or 1)
        last_iter = biter or 1
        for itr in range(1, max_iters+1):
            it = min(itr, last_iter)
            pv = cat_model.predict_proba(X_val_p, ntree_end=it)[:, 1]
            pt = cat_model.predict_proba(X_test_p, ntree_end=it)[:, 1]
            arr_val.append(pv)
            arr_test.append(pt)
        return np.vstack(arr_val[:max_iters]), np.vstack(arr_test[:max_iters])
    return None, None

# choose a reasonable max_iters: take max(best iterations across models) or the previously computed max_iter_est
est_max = max_iter_est if max_iter_est > 0 else max(
    int(getattr(bst_final_lgb, "best_iteration", 1) or 1),
    int(getattr(bst_final_xgb, "best_iteration", 1) or 1),
    int(getattr(cat_model, "get_best_iteration", lambda: 1)() or 1)
)
MAX_ITERS_ENSEMBLE = est_max

probs_val_mats = {}
probs_test_mats = {}
for m in ["lgb", "xgb", "cat"]:
    pv_mat, pt_mat = get_probs_matrix_for_model(m, MAX_ITERS_ENSEMBLE)
    probs_val_mats[m] = pv_mat  # shape (iters, n_samples)
    probs_test_mats[m] = pt_mat

ensemble_val_acc = []
ensemble_test_acc = []
ensemble_val_f1 = []
ensemble_test_f1 = []

for itr in range(MAX_ITERS_ENSEMBLE):
    # average probs across models for iteration 'itr'
    probs_val_avg = np.mean([probs_val_mats[m][itr] for m in probs_val_mats.keys()], axis=0)
    probs_test_avg = np.mean([probs_test_mats[m][itr] for m in probs_test_mats.keys()], axis=0)
    preds_val = (probs_val_avg >= 0.5).astype(int)
    preds_test = (probs_test_avg >= 0.5).astype(int)
    ensemble_val_acc.append(accuracy_score(y_val, preds_val))
    ensemble_test_acc.append(accuracy_score(y_test, preds_test))
    ensemble_val_f1.append(f1_score(y_val, preds_val))
    ensemble_test_f1.append(f1_score(y_test, preds_test))

# Save ensemble accuracy curve
plt.figure(figsize=(8,4))
plt.plot(ensemble_val_acc, label="Ensemble val accuracy")
plt.plot(ensemble_test_acc, label="Ensemble test accuracy")
plt.xlabel("Iteration"); plt.ylabel("Accuracy")
plt.title("Ensemble (avg probs) Accuracy vs Iteration")
plt.legend(); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "ensemble_accuracy_vs_iteration_mix3.png"), dpi=150); plt.close()

# Save metrics at final iteration
final_iter = MAX_ITERS_ENSEMBLE - 1
metrics_summary = {
    "ensemble_val_acc_final": float(ensemble_val_acc[final_iter]),
    "ensemble_test_acc_final": float(ensemble_test_acc[final_iter]),
    "ensemble_val_f1_final": float(ensemble_val_f1[final_iter]),
    "ensemble_test_f1_final": float(ensemble_test_f1[final_iter]),
    "best_iterations": {
        "lgb_best_iter": int(getattr(bst_final_lgb, "best_iteration", 0) or 0),
        "xgb_best_iter": int(getattr(bst_final_xgb, "best_iteration", 0) or 0),
        "cat_best_iter": int(getattr(cat_model, "get_best_iteration", lambda: 0)() or 0)
    }
}
save_json(metrics_summary, os.path.join(OUT_DIR, "ensemble_metrics_summary_mix3.json"))

# ---------------- Calibration on validation and test evaluation ----------------
print("\nComputing ensemble probabilities on original validation and test sets for final evaluation and calibration...")

# For final evaluation, use avg of final model probabilities (best iteration for each model)
def get_final_probs_for_model(name):
    if name == "lgb":
        it = getattr(bst_final_lgb, "best_iteration", None) or None
        p_val = bst_final_lgb.predict(X_val_p, num_iteration=it)
        p_test = bst_final_lgb.predict(X_test_p, num_iteration=it)
        return p_val, p_test
    if name == "xgb":
        it = getattr(bst_final_xgb, "best_iteration", None) or None
        p_val = bst_final_xgb.predict(xgb.DMatrix(X_val_p), iteration_range=(0, it)) if it else bst_final_xgb.predict(xgb.DMatrix(X_val_p))
        p_test = bst_final_xgb.predict(xgb.DMatrix(X_test_p), iteration_range=(0, it)) if it else bst_final_xgb.predict(xgb.DMatrix(X_test_p))
        return p_val, p_test
    if name == "cat":
        it = int(getattr(cat_model, "get_best_iteration", lambda: 1)() or 1)
        p_val = cat_model.predict_proba(X_val_p, ntree_end=it)[:, 1]
        p_test = cat_model.predict_proba(X_test_p, ntree_end=it)[:, 1]
        return p_val, p_test
    return None, None

pvals = []
ptests = []
for m in ["lgb", "xgb", "cat"]:
    pv, pt = get_final_probs_for_model(m)
    pvals.append(pv.reshape(-1, 1))
    ptests.append(pt.reshape(-1, 1))

val_stack = np.hstack(pvals)
test_stack = np.hstack(ptests)
val_probs_mean = val_stack.mean(axis=1)
test_probs_mean = test_stack.mean(axis=1)

# isotonic calibrator on validation
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(val_probs_mean, y_val)
joblib.dump(iso, os.path.join(OUT_DIR, "isotonic_calibrator_hybrid_mix3.joblib"))
print("Saved isotonic calibrator.")

val_probs_cal = iso.transform(val_probs_mean)
test_probs_cal = iso.transform(test_probs_mean)

# choose best threshold on calibrated val probs
thresholds = np.linspace(0.01, 0.99, 99)
best_th = 0.5
best_f1 = -1.0
for th in thresholds:
    preds_th = (val_probs_cal >= th).astype(int)
    f1t = f1_score(y_val, preds_th)
    if f1t > best_f1:
        best_f1 = f1t
        best_th = th
print(f"Chosen threshold on calibrated val: {best_th:.3f} (F1={best_f1:.4f})")
save_json({"best_threshold": float(best_th), "best_val_f1": float(best_f1)}, os.path.join(OUT_DIR, "threshold_info_hybrid_mix3.json"))

# Evaluate ensemble on test set
preds_test = (test_probs_cal >= best_th).astype(int)

acc = accuracy_score(y_test, preds_test)
prec = precision_score(y_test, preds_test)
rec = recall_score(y_test, preds_test)
f1s = f1_score(y_test, preds_test)
fpr, tpr, _ = roc_curve(y_test, test_probs_mean)
roc_auc = auc(fpr, tpr)
prec_vals, recall_vals, _ = precision_recall_curve(y_test, test_probs_mean)
pr_auc = auc(recall_vals, prec_vals)

print("Test metrics:")
print(f" Accuracy: {acc:.4f}")
print(f" Precision: {prec:.4f}")
print(f" Recall: {rec:.4f}")
print(f" F1: {f1s:.4f}")
print(f" ROC AUC: {roc_auc:.4f}")
print(f" PR AUC: {pr_auc:.4f}")

report = classification_report(y_test, preds_test, digits=4)
with open(os.path.join(OUT_DIR, "classification_report_hybrid_mix3.txt"), "w") as f:
    f.write(f"Threshold used: {best_th:.3f}\n\n")
    f.write(report)

from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Compute confusion matrix
cm = confusion_matrix(y_test, preds_test)
cm_path = os.path.join(OUT_DIR, "confusion_matrix_hybrid_mix3.png")

# Save numeric CM values as JSON
save_json({"confusion_matrix": cm.tolist()}, os.path.join(OUT_DIR, "confusion_matrix_hybrid_mix3.json"))

# Plot and save image
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Venomous", "Venomous"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix – Hybrid Ensemble (Test Set)")
plt.tight_layout()
plt.savefig(cm_path, dpi=150)
plt.close()

print("Saved confusion matrix to:", cm_path)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Hybrid Ensemble (Test Set)")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_curve_hybrid_mix3.png"), dpi=150)
plt.close()

plt.figure(figsize=(6,6))
plt.plot(recall_vals, prec_vals, label=f"PR curve (AUC = {pr_auc:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision–Recall Curve – Hybrid Ensemble (Test Set)")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pr_curve_hybrid_mix3.png"), dpi=150)
plt.close()


metrics = {
    "accuracy": float(acc),
    "precision": float(prec),
    "recall": float(rec),
    "f1": float(f1s),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "threshold": float(best_th),
    "n_base_models": 3,
    "pca_components": PCA_COMPONENTS if pca is not None else None
}
save_json(metrics, os.path.join(OUT_DIR, "test_metrics_hybrid_mix3.json"))
print("Saved classification report and metrics.")

# save artifact manifest
artifact_info = {
    "scaler": scaler_path,
    "pca": (pca_path if pca is not None else None),
    "igwo_best_params": os.path.join(OUT_DIR, "igwo_best_params_mix3.json"),
    "oof_meta": os.path.join(OUT_DIR, "meta_logistic_oof_mix3.joblib"),
    "fold_oof_models": os.path.join(OUT_DIR, "fold_base_models_oof_mix3.joblib"),
    "final_base_models": [final_models["lgb"]["path"], final_models["xgb"]["path"], final_models["cat"]["path"]],
    "calibrator": os.path.join(OUT_DIR, "isotonic_calibrator_hybrid_mix3.joblib"),
    "threshold_info": os.path.join(OUT_DIR, "threshold_info_hybrid_mix3.json"),
    "metrics": os.path.join(OUT_DIR, "test_metrics_hybrid_mix3.json"),
    "classification_report": os.path.join(OUT_DIR, "classification_report_hybrid_mix3.txt")
}
save_json(artifact_info, os.path.join(OUT_DIR, "artifacts_hybrid_mix3.json"))

print("\nAll artifacts saved in:", OUT_DIR)
print("Done.")
