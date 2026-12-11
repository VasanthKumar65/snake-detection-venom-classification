"""
Predicts whether an input snake image is VENOMOUS or NON-VENOMOUS
using the trained hybrid stacking model (LightGBM + XGBoost + ExtraTrees + Logistic Meta + Calibration).

Compatible with artifacts from: src/04_train_classifier.py

Usage:
    python src/predict_image.py --img path/to/snake.jpg
"""

import os
import sys
import json
import argparse
import joblib
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier

# ---------------- CONFIG ----------------
from config import ARTIFACTS_JSON, resolve_artifact_path

_ap = argparse.ArgumentParser(description="Venomous / non-venomous prediction for one snake image")
_ap.add_argument("--img", required=True, help="Path to the snake image")
_ap.add_argument("--artifacts", default=ARTIFACTS_JSON, help="Path to the classifier artifacts JSON")
ARGS = _ap.parse_args()
ARTIFACTS_PATH = ARGS.artifacts
IMAGE_PATH = ARGS.img

# ---------------- IMAGE FEATURE EXTRACTION ----------------
def load_efficientnet_features(model_name="efficientnet-b3"):
    print(f"Loading EfficientNet backbone ({model_name})...")
    model = EfficientNet.from_pretrained(model_name)
    model.eval()
    return model

def extract_features(model, image_path):
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(image_path).convert("RGB")
    img_t = tfm(img).unsqueeze(0)
    with torch.no_grad():
        feats = model.extract_features(img_t)
        pooled = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1))
        vec = pooled.view(pooled.size(0), -1).cpu().numpy()
    return vec

# ---------------- LOAD MODEL ARTIFACTS ----------------
print("Loading model artifacts...")
with open(ARTIFACTS_PATH, "r") as f:
    artifacts = json.load(f)
# paths in the JSON are relative to the JSON's own folder
for _k, _v in list(artifacts.items()):
    if isinstance(_v, str):
        artifacts[_k] = resolve_artifact_path(_v, ARTIFACTS_PATH)
    elif isinstance(_v, list):
        artifacts[_k] = [resolve_artifact_path(_x, ARTIFACTS_PATH) for _x in _v]

# Load scaler
scaler = joblib.load(artifacts["scaler"])
print("Scaler loaded.")

# Load PCA (optional)
if artifacts.get("pca"):
    pca = joblib.load(artifacts["pca"])
    print("PCA loaded.")
else:
    pca = None

# Load base models
base_model_paths = artifacts["final_base_models"]
print(f"Found {len(base_model_paths)} base models.")

# Expected order: [LGB, XGB, ET]
lgb_model = joblib.load(base_model_paths[0])
xgb_model = xgb.Booster()
xgb_model.load_model(base_model_paths[1])
et_model = joblib.load(base_model_paths[2])
print("Loaded LightGBM, XGBoost, and ExtraTrees models.")

# Load final meta-learner and calibrator
meta_model = joblib.load(artifacts["final_meta"])
print("Meta-learner (Logistic Regression) loaded.")
calibrator = joblib.load(artifacts["calibrator"])
print("Isotonic calibrator loaded.")

# Load threshold
with open(artifacts["threshold_info"], "r") as f:
    th_info = json.load(f)
best_th = th_info["best_threshold"]
print(f"Using threshold: {best_th:.3f}")

# ---------------- PREDICTION PIPELINE ----------------
def predict_image(img_path):
    print(f"\nProcessing image: {img_path}")
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    # Step 1: Extract CNN features
    backbone = load_efficientnet_features("efficientnet-b3")
    feats = extract_features(backbone, img_path)
    print("Feature vector shape:", feats.shape)

    # Step 2: Apply scaler (and PCA if available)
    feats_scaled = scaler.transform(feats)
    if pca is not None:
        feats_scaled = pca.transform(feats_scaled)

    # Step 3: Get probabilities from each base model
    probs = []

    # LightGBM
    p_lgb = lgb_model.predict(feats_scaled, num_iteration=getattr(lgb_model, "best_iteration", None) or None)
    probs.append(p_lgb.reshape(-1, 1))

    # XGBoost
    dtest = xgb.DMatrix(feats_scaled)
    bi = getattr(xgb_model, "best_iteration", None)  # same trees as used for the test metrics
    p_xgb = xgb_model.predict(dtest, iteration_range=(0, int(bi))) if bi else xgb_model.predict(dtest)
    probs.append(p_xgb.reshape(-1, 1))

    # ExtraTrees
    p_et = et_model.predict_proba(feats_scaled)[:, 1]
    probs.append(p_et.reshape(-1, 1))

    # Step 4: Stack predictions and pass through final meta-learner
    stacked = np.hstack(probs)
    meta_prob = meta_model.predict_proba(stacked)[:, 1]

    # Step 5: Apply isotonic calibration
    calibrated_prob = calibrator.transform(meta_prob)

    # Step 6: Thresholding for final class
    label = int(calibrated_prob[0] >= best_th)
    label_name = "VENOMOUS" if label == 1 else "NON-VENOMOUS"

    print("\n=== PREDICTION RESULT ===")
    print(f"Image: {os.path.basename(img_path)}")
    print(f"Predicted Class: {label_name}")
    print(f"Calibrated Probability: {calibrated_prob[0]:.4f}")
    print(f"Threshold used: {best_th:.3f}")
    print("==========================")

    return label_name, float(calibrated_prob[0])

# ---------------- RUN PREDICTION ----------------
if __name__ == "__main__":
    predict_image(IMAGE_PATH)
