# 10_train_hybrid_igwo_stacking_mix3.py
"""
Full hybrid training pipeline (IGWO for LGB/XGB/ExtraTrees + stacking + final ensemble).
Replaces CatBoost with ExtraTreesClassifier and performs FULL IGWO search (Option 1).
Saves PNG + CSV versions for all curves (train/val/test, base models and ensemble),
retains original functionality (OOF stacking, final meta-learner, isotonic calibration, artifacts).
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
from collections import defaultdict

# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve,
    classification_report, confusion_matrix, ConfusionMatrixDisplay, log_loss
)
from sklearn.ensemble import ExtraTreesClassifier

# boosters
import lightgbm as lgb
import xgboost as xgb

# plotting
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---------------- CONFIG ----------------
from config import CNN_FEATURES_DIR, CLASSIFIER_DIR, CLASSIFIER_REPORTS_DIR
OUT_DIR = CLASSIFIER_DIR              # model files + artifacts JSON
REPORT_DIR = CLASSIFIER_REPORTS_DIR   # plots, curves, summaries
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TRAIN_FEAT = os.path.join(CNN_FEATURES_DIR, "features_cnn_train.pkl")
VAL_FEAT   = os.path.join(CNN_FEATURES_DIR, "features_cnn_val.pkl")
TEST_FEAT  = os.path.join(CNN_FEATURES_DIR, "features_cnn_test.pkl")

# script-level random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# IGWO hyper-search settings (short runs used for fitness)
POPULATION = 12        # keep >=3 (IGWO needs at least 3)
ITERATIONS = 20        # IGWO iterations (increase for heavy training)
EVAL_ROUNDS = 200      # short runs used in IGWO fitness (for boosting models)
EARLY_STOPPING = 30

# stacking / final training settings
N_FOLDS = 5
ENSEMBLE_SEEDS = [42, 7, 2025]
FINAL_NUM_BOOST_ROUND = 2000
FINAL_EARLY_STOPPING = 100
FINAL_VAL_SPLIT = 0.10  # internal split for early stopping

# plotting caps
MAX_PLOT_ITERS = 500
SAMPLE_ITERS = True

# PCA (optional)
PCA_COMPONENTS = None

# ============================================================
# Model defaults (GPU for LGB/XGB)
# ============================================================
LGB_DEFAULTS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "verbosity": -1,
    "num_threads": 6,
    # if LightGBM build supports GPU these keys will be used; otherwise it falls back to CPU
    "device": "gpu",
    "gpu_platform_id": 0,
    "gpu_device_id": 0,
}

XGB_DEFAULTS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "gpu_hist",
    "verbosity": 0,
}

# ============================================================
# Environment quick checks
# ============================================================
print("🧠 Environment checks:")
try:
    print(" LightGBM version:", lgb.__version__)
except Exception:
    print(" LightGBM import OK (no version).")
try:
    print(" XGBoost version:", xgb.__version__)
except Exception:
    print(" XGBoost import OK (no version).")
try:
    import torch
    print(" Torch installed. CUDA available:", torch.cuda.is_available())
except Exception:
    print(" Torch not installed or not available.")
print(" ExtraTrees (sklearn) import OK.")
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

def save_curve_csv(path, iters, series_dict):
    """
    Save iteration-based curves to CSV.
    iters: list-like of iteration numbers
    series_dict: dict[name -> list/array of same length as iters]
    """
    df = pd.DataFrame({"iteration": list(iters)})
    for k, v in series_dict.items():
        df[k] = np.array(v)
    df.to_csv(path, index=False)

def ensure_list(x):
    return list(x) if not isinstance(x, list) and not isinstance(x, np.ndarray) else x

# ---------------- load features ----------------
print("Loading CNN features...")
X_train, ids_train, y_train = safe_load_pkl(TRAIN_FEAT)
X_val, ids_val, y_val     = safe_load_pkl(VAL_FEAT)
X_test, ids_test, y_test  = safe_load_pkl(TEST_FEAT)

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

scaler_path = os.path.join(OUT_DIR, "scaler_cnn_hybrid_mix3_et.joblib")
joblib.dump(scaler, scaler_path)
print("Saved scaler:", scaler_path)

if PCA_COMPONENTS and (PCA_COMPONENTS > 0) and (PCA_COMPONENTS < X_train_s.shape[1]):
    print(f"Fitting PCA (n_components={PCA_COMPONENTS}) ...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_SEED)
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p   = pca.transform(X_val_s)
    X_test_p  = pca.transform(X_test_s)
    pca_path = os.path.join(OUT_DIR, f"pca_cnn_{PCA_COMPONENTS}_mix3_et.joblib")
    joblib.dump(pca, pca_path)
    print("Saved PCA:", pca_path)
else:
    pca = None
    pca_path = None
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
        lows = self.bounds[:, 0]
        highs = self.bounds[:, 1]
        return np.minimum(np.maximum(x, lows), highs)

    def optimize(self):
        # evaluate initial population
        for i in range(self.pop):
            try:
                self.fitness[i] = float(self.fitness_fn(self.population[i]))
            except Exception:
                self.fitness[i] = -np.inf
        # sort
        idx = np.argsort(-self.fitness)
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
                for leader in (alpha, beta, delta):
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
            alpha_score = float(self.fitness[idx[0]])
            history.append((t, alpha_score))
            print(f"IGWO iter {t+1}/{self.iters} best F1={alpha_score:.4f}")
        return alpha, float(alpha_score), history

# ---------------- Fitness functions for each booster ----------------
print("\nBuilding IGWO fitness functions (short LightGBM, XGBoost, ExtraTrees runs)...")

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
            bst = lgb.train(
                params,
                dtrain,
                num_boost_round=EVAL_ROUNDS,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING)]
            )
            best_it = getattr(bst, "best_iteration", None)
            if best_it is None or int(best_it) <= 0:
                best_it = EVAL_ROUNDS
            preds = bst.predict(X_v, num_iteration=int(best_it))
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception:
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
                "tree_method": "gpu_hist" if XGB_DEFAULTS.get("tree_method","").startswith("gpu") else "hist"
            }
            dtrain = xgb.DMatrix(X_tr, label=y_tr)
            dval = xgb.DMatrix(X_v, label=y_v)
            bst = xgb.train(params, dtrain, num_boost_round=EVAL_ROUNDS, evals=[(dval, "valid")], early_stopping_rounds=EARLY_STOPPING, verbose_eval=False)
            best_it = getattr(bst, "best_iteration", None)
            if best_it is None or int(best_it) <= 0:
                best_it = EVAL_ROUNDS
            preds = bst.predict(dval, iteration_range=(0, int(best_it)))
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception:
            return 0.0
    return fitness

def make_fitness_et(X_tr, y_tr, X_v, y_v, seed=RANDOM_SEED):
    """
    Fitness for ExtraTrees: pos vector:
      [n_estimators, max_depth, max_features, min_samples_split, min_samples_leaf]
    IGWO searches these; returns validation F1 (pos_label=1).
    """
    from sklearn.ensemble import ExtraTreesClassifier
    def fitness(pos):
        try:
            n_estimators = int(round(pos[0]))
            max_depth = int(round(pos[1]))
            max_features = float(pos[2])
            min_samples_split = int(round(pos[3]))
            min_samples_leaf = int(round(pos[4]))

            n_estimators = max(10, min(2000, n_estimators))
            max_depth = None if max_depth <= 0 else max(1, min(100, max_depth))
            max_features = max(0.05, min(1.0, max_features))
            min_samples_split = max(2, min(100, min_samples_split))
            min_samples_leaf = max(1, min(100, min_samples_leaf))

            # build ET model (fast, parallel)
            model = ExtraTreesClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                max_features=max_features,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                n_jobs=-1,
                random_state=int(seed),
                bootstrap=False
            )
            model.fit(X_tr, y_tr)
            preds = model.predict_proba(X_v)[:, 1]
            preds_bin = (preds >= 0.5).astype(int)
            f1_pos = f1_score(y_v, preds_bin, pos_label=1)
            # if degenerate predictions (all one class) penalize slightly
            if np.unique(preds_bin).size == 1:
                f1_pos *= 0.05
            return float(f1_pos)
        except Exception:
            return 0.0
    return fitness

# ---------------- Run IGWO for each booster (short runs) ----------------
print("\nRunning IGWO hyperparameter optimization for LGB/XGB/ET (this can take long)...")

bounds_lgb = [
    (1e-4, 0.3),   # lr
    (2, 512),      # num_leaves
    (1, 16),       # max_depth
    (0.2, 1.0),    # feature_fraction
    (0.1, 8.0)     # scale_pos_weight
]

bounds_xgb = [
    (1e-4, 0.3),   # lr
    (1, 16),       # max_depth
    (0.2, 1.0),    # colsample_bytree
    (0.2, 1.0),    # subsample
    (0.1, 8.0)     # scale_pos_weight
]

# ET bounds: n_estimators, max_depth, max_features, min_samples_split, min_samples_leaf
bounds_et = [
    (50, 1000),    # n_estimators
    (0, 80),       # max_depth (0 -> None)
    (0.1, 1.0),    # max_features
    (2, 50),       # min_samples_split
    (1, 20)        # min_samples_leaf
]

fitness_lgb = make_fitness_lgb(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)
fitness_xgb = make_fitness_xgb(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)
fitness_et  = make_fitness_et(X_train_p, y_train, X_val_p, y_val, seed=RANDOM_SEED)

igwo_lgb = IGWO(fitness_lgb, bounds_lgb, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED)
best_pos_lgb, best_score_lgb, hist_lgb = igwo_lgb.optimize()
print("LGB IGWO done. Best F1:", best_score_lgb)

igwo_xgb = IGWO(fitness_xgb, bounds_xgb, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED+1)
best_pos_xgb, best_score_xgb, hist_xgb = igwo_xgb.optimize()
print("XGB IGWO done. Best F1:", best_score_xgb)

igwo_et = IGWO(fitness_et, bounds_et, pop=POPULATION, iters=ITERATIONS, seed=RANDOM_SEED+2)
best_pos_et, best_score_et, hist_et = igwo_et.optimize()
print("ET IGWO done. Best F1:", best_score_et)

save_json({
    "lgb_best_pos": best_pos_lgb.tolist(), "lgb_best_f1": best_score_lgb,
    "xgb_best_pos": best_pos_xgb.tolist(), "xgb_best_f1": best_score_xgb,
    "et_best_pos": best_pos_et.tolist(), "et_best_f1": best_score_et,
}, os.path.join(OUT_DIR, "igwo_best_params_mix3_et.json"))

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

    best_iter_bst = getattr(bst, "best_iteration", None)
    if best_iter_bst is None or int(best_iter_bst) <= 0:
        preds_val_fold = bst.predict(X_val_fold)
    else:
        preds_val_fold = bst.predict(X_val_fold, num_iteration=int(best_iter_bst))

    oof_single[valid_idx] = preds_val_fold

    fold_models.append(bst)
    evals_results_per_fold.append(evals_result)

# Meta training (OOF)
X_meta = oof_single.reshape(-1, 1)
y_meta = y_comb.copy()

print("\nTraining meta-learner (LogisticRegression) on OOF predictions...")
meta_clf = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=RANDOM_SEED)
meta_clf.fit(X_meta, y_meta)

joblib.dump(meta_clf, os.path.join(OUT_DIR, "meta_logistic_oof_mix3_et.joblib"))
joblib.dump(fold_models, os.path.join(OUT_DIR, "fold_base_models_oof_mix3_et.joblib"))
print("Saved OOF fold models and meta-learner.")

# ---------------- Train final ensemble base models (LGB, XGB, ET) ----------------
print("\nTraining final base models on the TRAIN split only (LightGBM, XGBoost, ExtraTrees)")
print("VAL stays unseen: it is used only for the meta-learner, isotonic calibration and threshold.")

final_models = {}
final_evals = {}

# TRAIN split only. (Training on train+val would leak: the meta-learner, calibrator and
# threshold below are fitted on VAL predictions, so VAL must be unseen by the base models.)
X_full = X_train_p
y_full = y_train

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
lgb_model_path = os.path.join(OUT_DIR, "lgb_final_mix3_et_seed_{}.pkl".format(ENSEMBLE_SEEDS[0]))
joblib.dump(bst_final_lgb, lgb_model_path)
final_models["lgb"] = {"model": bst_final_lgb, "path": lgb_model_path}
final_evals["lgb"] = evals_result_lgb
print("Saved final LightGBM model:", lgb_model_path)

# -- XGBoost final
print("\nTraining final XGBoost model...")
params_xgb = {
    "eta": float(best_pos_xgb[0]),
    "max_depth": int(round(best_pos_xgb[1])),
    "colsample_bytree": float(best_pos_xgb[2]),
    "subsample": float(best_pos_xgb[3]),
    "scale_pos_weight": float(best_pos_xgb[4]),
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "verbosity": 0,
    "tree_method": "gpu_hist"  # request GPU
}
dtrain_xgb = xgb.DMatrix(X_tr_full, label=y_tr_full)
dval_xgb = xgb.DMatrix(X_val_full_internal, label=y_val_full_internal)
watchlist = [(dtrain_xgb, "train"), (dval_xgb, "valid")]
bst_final_xgb = xgb.train(params_xgb, dtrain_xgb, num_boost_round=FINAL_NUM_BOOST_ROUND, evals=watchlist, early_stopping_rounds=FINAL_EARLY_STOPPING, verbose_eval=200)
xgb_model_path = os.path.join(OUT_DIR, "xgb_final_mix3_et_seed_{}.model".format(ENSEMBLE_SEEDS[1]))
bst_final_xgb.save_model(xgb_model_path)
final_models["xgb"] = {"model": bst_final_xgb, "path": xgb_model_path}
# attempt to extract best_iteration for XGB
try:
    final_evals["xgb"] = {"best_iteration": int(getattr(bst_final_xgb, "best_iteration", None) or getattr(bst_final_xgb, "best_ntree_limit", None) or 1)}
except Exception:
    final_evals["xgb"] = {}
print("Saved final XGBoost model:", xgb_model_path)

# -- ExtraTrees final
print("\nTraining final ExtraTrees model...")
# Extract best pos for ET found by IGWO
n_estimators_et = int(round(best_pos_et[0]))
max_depth_et = None if int(round(best_pos_et[1])) <= 0 else int(round(best_pos_et[1]))
max_features_et = float(best_pos_et[2])
min_samples_split_et = int(round(best_pos_et[3]))
min_samples_leaf_et = int(round(best_pos_et[4]))

# cap n_estimators reasonably if user requested extremes
n_estimators_et = max(10, min(2000, n_estimators_et))

et_model = ExtraTreesClassifier(
    n_estimators=n_estimators_et,
    max_depth=max_depth_et,
    max_features=max_features_et,
    min_samples_split=min_samples_split_et,
    min_samples_leaf=min_samples_leaf_et,
    n_jobs=-1,
    random_state=int(ENSEMBLE_SEEDS[2]),
    bootstrap=False
)
et_model.fit(X_tr_full, y_tr_full)
et_model_path = os.path.join(OUT_DIR, "et_final_mix3_et_seed_{}.pkl".format(ENSEMBLE_SEEDS[2]))
joblib.dump(et_model, et_model_path)
final_models["et"] = {"model": et_model, "path": et_model_path}
final_evals["et"] = {"n_estimators": n_estimators_et}
print("Saved final ExtraTrees model:", et_model_path)
print(f"Chosen ET n_estimators={n_estimators_et}, max_depth={max_depth_et}, max_features={max_features_et}, min_samples_split={min_samples_split_et}, min_samples_leaf={min_samples_leaf_et}")

# ---------------- Helper utilities for per-iteration predictions ----------------
def safe_best_iteration(model, model_type):
    """
    Return an integer best iteration (>=1) for the model.
    For ET we return n_estimators.
    """
    try:
        if model_type == "lgb":
            bi = getattr(model, "best_iteration", None)
            if bi is None:
                return 1
            return max(1, int(bi))
        if model_type == "xgb":
            bi = getattr(model, "best_iteration", None)
            if bi is None:
                bi = getattr(model, "best_ntree_limit", None)
            if bi is None:
                return 1
            return max(1, int(bi))
        if model_type == "et":
            bi = getattr(model, "n_estimators", None)
            if bi is None or int(bi) <= 0:
                return 1
            return max(1, int(bi))
    except Exception:
        return 1

def lgb_preds_per_iters(bst, X, iters_list):
    preds = []
    for it in iters_list:
        preds.append(bst.predict(X, num_iteration=int(it)))
    return preds

def xgb_preds_per_iters(bst, X, iters_list):
    d = xgb.DMatrix(X)
    preds = []
    for it in iters_list:
        try:
            preds.append(bst.predict(d, iteration_range=(0, int(it))))
        except Exception:
            # fallback to predict all
            preds.append(bst.predict(d))
    return preds

def et_preds_per_iters(model, X, iters_list):
    """
    Build staged predictions using the trained model's estimators_ list.
    For k in iters_list, average first k trees' proba outputs.
    Returns list of arrays (length len(iters_list)), each is n_samples probabilities.
    """
    try:
        ests = getattr(model, "estimators_", None)
        if ests is None:
            p = model.predict_proba(X)[:, 1]
            return [p for _ in iters_list]
        per_tree_probs = []
        for est in ests:
            per_tree_probs.append(est.predict_proba(X)[:, 1])
        per_tree_probs = np.vstack(per_tree_probs)  # shape (n_trees, n_samples)
        cum_sum = np.cumsum(per_tree_probs, axis=0)
        preds = []
        n_trees = per_tree_probs.shape[0]
        for k in iters_list:
            k_idx = min(max(1, int(k)), n_trees)
            preds.append((cum_sum[k_idx - 1] / float(k_idx)))
        return preds
    except Exception:
        p = model.predict_proba(X)[:, 1]
        return [p for _ in iters_list]

# ---------------- Plotting per-iteration curves (loss & accuracy) ----------------
print("📊 Plotting per-iteration loss & accuracy curves for each final base model...")

def make_iter_list(best_it, max_plot_iters=MAX_PLOT_ITERS, sample=SAMPLE_ITERS):
    if max_plot_iters is None or best_it <= max_plot_iters or not sample:
        return list(range(1, max(1, best_it) + 1))
    arr = np.linspace(1, best_it, num=max_plot_iters, dtype=int)
    return sorted(list(dict.fromkeys(arr.tolist())))

# For each model compute iteration list and preds; also create and save CSVs
models_info = [
    ("LightGBM", bst_final_lgb, "lgb"),
    ("XGBoost", bst_final_xgb, "xgb"),
    ("ExtraTrees", et_model, "et")
]

for name, model, mtype in models_info:
    best_it = safe_best_iteration(model, mtype)
    iters = make_iter_list(best_it)
    try:
        if mtype == "lgb":
            preds_val_list = lgb_preds_per_iters(model, X_val_p, iters)
            preds_train_list = lgb_preds_per_iters(model, X_tr_full, iters)
            preds_test_list = lgb_preds_per_iters(model, X_test_p, iters)
        elif mtype == "xgb":
            preds_val_list = xgb_preds_per_iters(model, X_val_p, iters)
            preds_train_list = xgb_preds_per_iters(model, X_tr_full, iters)
            preds_test_list = xgb_preds_per_iters(model, X_test_p, iters)
        else:
            preds_val_list = et_preds_per_iters(model, X_val_p, iters)
            preds_train_list = et_preds_per_iters(model, X_tr_full, iters)
            preds_test_list = et_preds_per_iters(model, X_test_p, iters)

        val_losses = [log_loss(y_val, p) for p in preds_val_list]
        train_losses = [log_loss(y_tr_full, p) for p in preds_train_list]
        test_losses = [log_loss(y_test, p) for p in preds_test_list]

        val_accs = [accuracy_score(y_val, (p > 0.5).astype(int)) for p in preds_val_list]
        train_accs = [accuracy_score(y_tr_full, (p > 0.5).astype(int)) for p in preds_train_list]
        test_accs = [accuracy_score(y_test, (p > 0.5).astype(int)) for p in preds_test_list]

    except Exception as e:
        print(f"Warning: could not compute per-iteration metrics for {name}: {e}")
        # fallback single-point
        iters = [1]
        if mtype == "lgb":
            p_val = model.predict(X_val_p)
            p_train = model.predict(X_tr_full)
            p_test = model.predict(X_test_p)
            probs_val = p_val
            probs_train = p_train
            probs_test = p_test
        else:
            probs_val = model.predict_proba(X_val_p)[:,1]
            probs_train = model.predict_proba(X_tr_full)[:,1]
            probs_test = model.predict_proba(X_test_p)[:,1]
        val_losses = [log_loss(y_val, probs_val)]
        train_losses = [log_loss(y_tr_full, probs_train)]
        test_losses = [log_loss(y_test, probs_test)]
        val_accs = [accuracy_score(y_val, (probs_val>0.5).astype(int))]
        train_accs = [accuracy_score(y_tr_full, (probs_train>0.5).astype(int))]
        test_accs = [accuracy_score(y_test, (probs_test>0.5).astype(int))]

    # save PNGs
    plt.figure(figsize=(7, 5))
    plt.plot(iters, train_losses, label="Train Loss")
    plt.plot(iters, val_losses, label="Validation Loss")
    plt.plot(iters, test_losses, label="Test Loss")
    plt.title(f"{name} Loss per Iteration")
    plt.xlabel("Iteration"); plt.ylabel("Binary Log Loss")
    plt.legend(); plt.grid(True)
    png_loss = os.path.join(REPORT_DIR, f"{name.lower()}_loss_curve.png")
    plt.savefig(png_loss)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(iters, train_accs, label="Train Accuracy")
    plt.plot(iters, val_accs, label="Validation Accuracy")
    plt.plot(iters, test_accs, label="Test Accuracy")
    plt.title(f"{name} Accuracy per Iteration")
    plt.xlabel("Iteration"); plt.ylabel("Accuracy")
    plt.legend(); plt.grid(True)
    png_acc = os.path.join(REPORT_DIR, f"{name.lower()}_acc_curve.png")
    plt.savefig(png_acc)
    plt.close()

    # save CSVs (iterations + train/val/test losses & accs)
    csv_loss = os.path.join(REPORT_DIR, f"{name.lower()}_loss_curve.csv")
    save_curve_csv(csv_loss, iters, {"train_loss": train_losses, "val_loss": val_losses, "test_loss": test_losses})

    csv_acc = os.path.join(REPORT_DIR, f"{name.lower()}_acc_curve.csv")
    save_curve_csv(csv_acc, iters, {"train_acc": train_accs, "val_acc": val_accs, "test_acc": test_accs})

    print(f"Saved {name} curves: {png_loss}, {png_acc}, {csv_loss}, {csv_acc}")

print("✅ Saved per-iteration curves for LGB, XGB, ET.")

# ---------------- Ensemble per-iteration accuracy & loss curves (avg prob) ----------------
print("📈 Computing ensemble (avg prob) accuracy vs iteration...")

# Determine best iterations
best_iters = {
    "lgb": safe_best_iteration(bst_final_lgb, "lgb"),
    "xgb": safe_best_iteration(bst_final_xgb, "xgb"),
    "et": safe_best_iteration(et_model, "et")
}
MAX_ITERS_ENSEMBLE = max(best_iters.values())

def get_probs_matrix_for_model(name, max_iters):
    if name == 'lgb':
        iters = list(range(1, max_iters+1))
        preds_list = lgb_preds_per_iters(bst_final_lgb, X_val_p, iters)
        preds_test_list = lgb_preds_per_iters(bst_final_lgb, X_test_p, iters)
        preds_train_list = lgb_preds_per_iters(bst_final_lgb, X_tr_full, iters)
        return np.vstack(preds_train_list), np.vstack(preds_list), np.vstack(preds_test_list)
    if name == 'xgb':
        iters = list(range(1, max_iters+1))
        preds_list = xgb_preds_per_iters(bst_final_xgb, X_val_p, iters)
        preds_test_list = xgb_preds_per_iters(bst_final_xgb, X_test_p, iters)
        preds_train_list = xgb_preds_per_iters(bst_final_xgb, X_tr_full, iters)
        return np.vstack(preds_train_list), np.vstack(preds_list), np.vstack(preds_test_list)
    if name == 'et':
        iters = list(range(1, max_iters+1))
        preds_list = et_preds_per_iters(et_model, X_val_p, iters)
        preds_test_list = et_preds_per_iters(et_model, X_test_p, iters)
        preds_train_list = et_preds_per_iters(et_model, X_tr_full, iters)
        return np.vstack(preds_train_list), np.vstack(preds_list), np.vstack(preds_test_list)
    return None, None, None

probs_train_mats = {}
probs_val_mats = {}
probs_test_mats = {}
for m in ["lgb", "xgb", "et"]:
    ptr, pv, pt = get_probs_matrix_for_model(m, MAX_ITERS_ENSEMBLE)
    probs_train_mats[m] = ptr
    probs_val_mats[m] = pv
    probs_test_mats[m] = pt

ensemble_train_acc = []
ensemble_val_acc = []
ensemble_test_acc = []
ensemble_train_loss = []
ensemble_val_loss = []
ensemble_test_loss = []

iters_ens = list(range(1, MAX_ITERS_ENSEMBLE+1))
for idx in range(MAX_ITERS_ENSEMBLE):
    probs_train = np.mean([probs_train_mats[m][idx] for m in probs_train_mats.keys()], axis=0)
    probs_val = np.mean([probs_val_mats[m][idx] for m in probs_val_mats.keys()], axis=0)
    probs_test = np.mean([probs_test_mats[m][idx] for m in probs_test_mats.keys()], axis=0)

    preds_train = (probs_train >= 0.5).astype(int)
    preds_val = (probs_val >= 0.5).astype(int)
    preds_test = (probs_test >= 0.5).astype(int)

    ensemble_train_acc.append(accuracy_score(y_tr_full, preds_train))
    ensemble_val_acc.append(accuracy_score(y_val, preds_val))
    ensemble_test_acc.append(accuracy_score(y_test, preds_test))

    eps = 1e-15
    pt_clip = np.clip(probs_train, eps, 1-eps)
    pv_clip = np.clip(probs_val, eps, 1-eps)
    ptest_clip = np.clip(probs_test, eps, 1-eps)
    ensemble_train_loss.append(-np.mean(y_tr_full * np.log(pt_clip) + (1-y_tr_full) * np.log(1-pt_clip)))
    ensemble_val_loss.append(-np.mean(y_val * np.log(pv_clip) + (1-y_val) * np.log(1-pv_clip)))
    ensemble_test_loss.append(-np.mean(y_test * np.log(ptest_clip) + (1-y_test) * np.log(1-ptest_clip)))

# save ensemble PNGs & CSVs
plt.figure(figsize=(7,5))
plt.plot(iters_ens, ensemble_train_acc, label="Train Accuracy")
plt.plot(iters_ens, ensemble_val_acc, label="Validation Accuracy")
plt.plot(iters_ens, ensemble_test_acc, label="Test Accuracy")
plt.title("Final Ensemble Accuracy per Iteration (avg-prob)")
plt.xlabel("Iteration"); plt.ylabel("Accuracy")
plt.legend(); plt.grid(True)
png_ens_acc = os.path.join(REPORT_DIR, "ensemble_accuracy_curve_et.png")
plt.savefig(png_ens_acc); plt.close()

plt.figure(figsize=(7,5))
plt.plot(iters_ens, ensemble_train_loss, label="Train Loss")
plt.plot(iters_ens, ensemble_val_loss, label="Validation Loss")
plt.plot(iters_ens, ensemble_test_loss, label="Test Loss")
plt.title("Final Ensemble Loss per Iteration (avg-prob)")
plt.xlabel("Iteration"); plt.ylabel("Binary Log Loss")
plt.legend(); plt.grid(True)
png_ens_loss = os.path.join(REPORT_DIR, "ensemble_loss_curve_et.png")
plt.savefig(png_ens_loss); plt.close()

csv_ens_acc = os.path.join(REPORT_DIR, "ensemble_accuracy_curve_et.csv")
csv_ens_loss = os.path.join(REPORT_DIR, "ensemble_loss_curve_et.csv")
save_curve_csv(csv_ens_acc, iters_ens, {"train_acc": ensemble_train_acc, "val_acc": ensemble_val_acc, "test_acc": ensemble_test_acc})
save_curve_csv(csv_ens_loss, iters_ens, {"train_loss": ensemble_train_loss, "val_loss": ensemble_val_loss, "test_loss": ensemble_test_loss})
print("✅ Saved ensemble accuracy & loss curves (PNG + CSV).")

# Save ensemble metrics at final iteration
final_iter = MAX_ITERS_ENSEMBLE - 1
metrics_summary = {
    "ensemble_train_acc_final": float(ensemble_train_acc[final_iter]),
    "ensemble_val_acc_final": float(ensemble_val_acc[final_iter]),
    "ensemble_test_acc_final": float(ensemble_test_acc[final_iter]),
    "ensemble_train_loss_final": float(ensemble_train_loss[final_iter]),
    "ensemble_val_loss_final": float(ensemble_val_loss[final_iter]),
    "ensemble_test_loss_final": float(ensemble_test_loss[final_iter]),
    "best_iterations": {
        "lgb_best_iter": int(best_iters["lgb"]),
        "xgb_best_iter": int(best_iters["xgb"]),
        "et_best_iter": int(best_iters["et"])
    }
}
save_json(metrics_summary, os.path.join(REPORT_DIR, "ensemble_metrics_summary_mix3_et.json"))

# ---------------- Final-stage meta-learner (super-learner) + calibration ----------------
print("\nComputing final stacked probs and training final LogisticRegression meta-learner...")

def get_final_probs_for_model(name):
    if name == "lgb":
        bi = safe_best_iteration(bst_final_lgb, "lgb")
        p_val = bst_final_lgb.predict(X_val_p, num_iteration=int(bi))
        p_test = bst_final_lgb.predict(X_test_p, num_iteration=int(bi))
        return p_val, p_test
    if name == "xgb":
        bi = safe_best_iteration(bst_final_xgb, "xgb")
        dval = xgb.DMatrix(X_val_p); dtest = xgb.DMatrix(X_test_p)
        try:
            p_val = bst_final_xgb.predict(dval, iteration_range=(0, int(bi)))
            p_test = bst_final_xgb.predict(dtest, iteration_range=(0, int(bi)))
        except Exception:
            p_val = bst_final_xgb.predict(dval)
            p_test = bst_final_xgb.predict(dtest)
        return p_val, p_test
    if name == "et":
        p_val = et_model.predict_proba(X_val_p)[:, 1]
        p_test = et_model.predict_proba(X_test_p)[:, 1]
        return p_val, p_test
    return None, None

pvals = []
ptests = []
for m in ["lgb", "xgb", "et"]:
    pv, pt = get_final_probs_for_model(m)
    pvals.append(pv.reshape(-1, 1))
    ptests.append(pt.reshape(-1, 1))

val_stack = np.hstack(pvals)   # shape (n_val, 3)
test_stack = np.hstack(ptests) # shape (n_test, 3)

# Train final logistic meta-learner on validation predictions (super-learner)
final_meta = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=RANDOM_SEED)
final_meta.fit(val_stack, y_val)
joblib.dump(final_meta, os.path.join(OUT_DIR, "final_meta_logistic_mix3_et.joblib"))
print("Saved final-stage LogisticRegression meta-learner.")

# Get meta probs
val_meta_probs = final_meta.predict_proba(val_stack)[:, 1]
test_meta_probs = final_meta.predict_proba(test_stack)[:, 1]

# isotonic calibrator on meta validation probs
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(val_meta_probs, y_val)
joblib.dump(iso, os.path.join(OUT_DIR, "isotonic_calibrator_hybrid_mix3_et.joblib"))
print("Saved isotonic calibrator (on meta outputs).")

val_meta_cal = iso.transform(val_meta_probs)
test_meta_cal = iso.transform(test_meta_probs)

# choose best threshold on calibrated val probs
thresholds = np.linspace(0.01, 0.99, 99)
best_th = 0.5
best_f1 = -1.0
for th in thresholds:
    preds_th = (val_meta_cal >= th).astype(int)
    f1t = f1_score(y_val, preds_th)
    if f1t > best_f1:
        best_f1 = f1t
        best_th = float(th)
print(f"Chosen threshold on calibrated meta val: {best_th:.3f} (F1={best_f1:.4f})")
save_json({"best_threshold": float(best_th), "best_val_f1": float(best_f1)}, os.path.join(OUT_DIR, "threshold_info_hybrid_mix3_et.json"))

# Evaluate final meta on test using calibrated probs
preds_test = (test_meta_cal >= best_th).astype(int)

acc = accuracy_score(y_test, preds_test)
prec = precision_score(y_test, preds_test)
rec = recall_score(y_test, preds_test)
f1s = f1_score(y_test, preds_test)
fpr, tpr, _ = roc_curve(y_test, test_meta_probs)
roc_auc = auc(fpr, tpr)
prec_vals, recall_vals, _ = precision_recall_curve(y_test, test_meta_probs)
pr_auc = auc(recall_vals, prec_vals)

print("Test metrics (FINAL meta-learner):")
print(f" Accuracy: {acc:.4f}")
print(f" Precision: {prec:.4f}")
print(f" Recall: {rec:.4f}")
print(f" F1: {f1s:.4f}")
print(f" ROC AUC: {roc_auc:.4f}")
print(f" PR AUC: {pr_auc:.4f}")

report = classification_report(y_test, preds_test, digits=4)
with open(os.path.join(OUT_DIR, "classification_report_hybrid_mix3_et.txt"), "w") as f:
    f.write(f"Threshold used: {best_th:.3f}\n\n")
    f.write(report)

# Confusion matrix
cm = confusion_matrix(y_test, preds_test)
save_json({"confusion_matrix": cm.tolist()}, os.path.join(REPORT_DIR, "confusion_matrix_hybrid_mix3_et.json"))
cm_path = os.path.join(REPORT_DIR, "confusion_matrix_hybrid_mix3_et.png")
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Venomous", "Venomous"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix – Hybrid Ensemble (Test Set) (Final Meta)")
plt.tight_layout()
plt.savefig(cm_path, dpi=150)
plt.close()
print("Saved confusion matrix to:", cm_path)

# ROC and PR curves for final meta
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Hybrid Ensemble (Test Set) (Final Meta)")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "roc_curve_hybrid_mix3_et.png"), dpi=150)
plt.close()

plt.figure(figsize=(6,6))
plt.plot(recall_vals, prec_vals, label=f"PR curve (AUC = {pr_auc:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision–Recall Curve – Hybrid Ensemble (Test Set) (Final Meta)")
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "pr_curve_hybrid_mix3_et.png"), dpi=150)
plt.close()

# Save CSVs for ROC/PR points
roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
roc_df.to_csv(os.path.join(REPORT_DIR, "roc_curve_hybrid_mix3_et.csv"), index=False)
pr_df = pd.DataFrame({"recall": recall_vals, "precision": prec_vals})
pr_df.to_csv(os.path.join(REPORT_DIR, "pr_curve_hybrid_mix3_et.csv"), index=False)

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
save_json(metrics, os.path.join(OUT_DIR, "test_metrics_hybrid_mix3_et.json"))
print("Saved classification report and metrics.")

# save artifact manifest
artifact_info = {
    "scaler": scaler_path,
    "pca": (pca_path if pca is not None else None),
    "igwo_best_params": os.path.join(OUT_DIR, "igwo_best_params_mix3_et.json"),
    "oof_meta": os.path.join(OUT_DIR, "meta_logistic_oof_mix3_et.joblib"),
    "fold_oof_models": os.path.join(OUT_DIR, "fold_base_models_oof_mix3_et.joblib"),
    "final_base_models": [final_models["lgb"]["path"], final_models["xgb"]["path"], final_models["et"]["path"]],
    "final_meta": os.path.join(OUT_DIR, "final_meta_logistic_mix3_et.joblib"),
    "calibrator": os.path.join(OUT_DIR, "isotonic_calibrator_hybrid_mix3_et.joblib"),
    "threshold_info": os.path.join(OUT_DIR, "threshold_info_hybrid_mix3_et.json"),
    "metrics": os.path.join(OUT_DIR, "test_metrics_hybrid_mix3_et.json"),
    "classification_report": os.path.join(OUT_DIR, "classification_report_hybrid_mix3_et.txt")
}
# store file names relative to the model folder so the project stays portable
def _rel(v):
    if isinstance(v, str):
        return os.path.basename(v)
    if isinstance(v, list):
        return [os.path.basename(x) for x in v]
    return v
artifact_info = {k: _rel(v) for k, v in artifact_info.items()}
save_json(artifact_info, os.path.join(OUT_DIR, "artifacts_hybrid_mix3_et.json"))

print("\nAll artifacts saved in:", OUT_DIR)
print("Done.")
