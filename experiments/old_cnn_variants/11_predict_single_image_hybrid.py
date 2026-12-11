"""
Predicts whether an input snake image is VENOMOUS or NON-VENOMOUS
using the trained hybrid stacking model (LightGBM + Logistic + Calibration).

Compatible with artifacts from: 10_train_hybrid_igwo_stacking.py
"""

import os
import json
import joblib
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
import lightgbm as lgb

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
OUT_DIR = os.path.join(BASE_DIR, "cnn_ml_model_output_hybrid")
ARTIFACTS_PATH = os.path.join(OUT_DIR, "artifacts_hybrid.json")

# Path of image to predict
IMAGE_PATH = r"c:\Users\Vasanth Kumar\Downloads\nv5.webp"   # <---- change this to your test image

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

# Load scaler
scaler = joblib.load(artifacts["scaler"])
print("Scaler loaded.")

# Load PCA (optional)
if artifacts.get("pca"):
    pca = joblib.load(artifacts["pca"])
    print("PCA loaded.")
else:
    pca = None

# Load final LightGBM base models
final_models = []
for mp in artifacts["final_base_models"]:
    bst = joblib.load(mp)
    final_models.append(bst)
print(f"Loaded {len(final_models)} base LightGBM models.")

# Load isotonic calibrator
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

    # Step 3: Ensemble prediction
    probs = []
    for bst in final_models:
        p = bst.predict(feats_scaled, num_iteration=bst.best_iteration or None)
        probs.append(p.reshape(-1, 1))
    probs = np.hstack(probs)
    prob_mean = probs.mean(axis=1)
    prob_cal = calibrator.transform(prob_mean)
    label = int(prob_cal >= best_th)
    label_name = "VENOMOUS" if label == 1 else "NON-VENOMOUS"

    print("\n=== PREDICTION RESULT ===")
    print(f"Image: {os.path.basename(img_path)}")
    print(f"Predicted Class: {label_name}")
    print(f"Calibrated Probability: {prob_cal[0]:.4f}")
    print(f"Threshold used: {best_th:.3f}")
    print("==========================")

    return label_name, float(prob_cal[0])

# ---------------- RUN PREDICTION ----------------
if __name__ == "__main__":
    predict_image(IMAGE_PATH)
