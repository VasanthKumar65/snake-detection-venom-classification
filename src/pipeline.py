#!/usr/bin/env python3
"""
realtime_snake_frcnn_pipeline.py

Unified pipeline for snake detection + VENOMOUS/NON-VENOMOUS classification
using:

 - Faster R-CNN (ResNet50-FPN) detector (trained on your COCO-style snake boxes)
 - EfficientNet-B3 backbone + hybrid ML ensemble (LightGBM/XGBoost/etc.)
 - Optional surrogate head for Grad-CAM heatmaps

Supports 3 modes:
 1) image  : single image or folder of images
 2) video  : offline processing of a video file (saves annotated video + CSV + heatmaps)
 3) webcam : real-time display from webcam (optional video recording, heatmaps, CSV)

Features:
 - Multiple snakes per frame
 - Each snake gets:
     * its own bounding box (different color)
     * VENOMOUS/NON-VENOMOUS label + probability
     * optional Grad-CAM heatmap saved as PNG
 - Per-frame CSV log (similar to your original script)
 - Per-detection CSV log (one row per snake per frame)
"""

import os
import time
import json
import argparse
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
# FastRCNNPredictor location changed between torchvision versions, so we handle both
try:
    from torchvision.models.detection import FastRCNNPredictor
except ImportError:
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

import joblib
from efficientnet_pytorch import EfficientNet

from config import (CNN_FEATURES_DIR, SURROGATE_PATH, ARTIFACTS_JSON,
                    DETECTOR_WEIGHTS, OUTPUTS_DIR, resolve_artifact_path)

# ---------------- CONFIG / DEFAULTS ----------------

# Paths (CNN feature pickles, surrogate head, models) come from config.py

IMAGE_BACKBONE_NAME = "efficientnet-b3"
IMAGE_SIZE = 224

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Default thresholds
DEFAULT_DET_SCORE_THRESH = 0.5  # per-box detection confidence from FasterRCNN
DEFAULT_VENOMOUS_THRESH = 0.5   # venomous probability threshold from ensemble

# Grad-CAM interval for video/webcam (compute every N frames to save time)
DEFAULT_XAI_INTERVAL = 8

# ---------------- COLOR PALETTE (for multiple snakes) ----------------
# BGR colors for OpenCV
BOX_COLORS = [
    (0, 0, 255),     # red
    (0, 255, 0),     # green
    (255, 0, 0),     # blue
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
    (255, 255, 0),   # cyan (BGR-ish)
    (128, 0, 255),
    (0, 128, 255),
    (128, 255, 0),
    (255, 128, 0),
]

# ---------------- BACKBONE & TRANSFORMS ----------------

def load_backbone(name: str, device: torch.device):
    model = EfficientNet.from_pretrained(name)
    model.eval()
    model.to(device)
    return model

def make_transform(image_size: int = IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize(max(image_size, 256)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ---------------- LOAD HYBRID ENSEMBLE ARTIFACTS ----------------

def load_artifacts(artifacts_path: str) -> Dict[str, Any]:
    if not os.path.exists(artifacts_path):
        raise FileNotFoundError(f"Artifacts JSON not found: {artifacts_path}")
    with open(artifacts_path, "r") as f:
        a = json.load(f)
    # paths in the JSON are relative to the JSON's own folder
    for k, v in list(a.items()):
        if isinstance(v, str):
            a[k] = resolve_artifact_path(v, artifacts_path)
        elif isinstance(v, list):
            a[k] = [resolve_artifact_path(x, artifacts_path) for x in v]

    loaded: Dict[str, Any] = {}
    loaded["scaler"] = joblib.load(a["scaler"]) if a.get("scaler") else None
    loaded["pca"] = joblib.load(a["pca"]) if a.get("pca") else None
    loaded["calibrator"] = joblib.load(a["calibrator"]) if a.get("calibrator") else None

    # threshold
    if a.get("threshold_info") and os.path.exists(a["threshold_info"]):
        with open(a["threshold_info"], "r") as fth:
            th = json.load(fth)
        loaded["threshold"] = float(th.get("best_threshold", DEFAULT_VENOMOUS_THRESH))
    else:
        loaded["threshold"] = DEFAULT_VENOMOUS_THRESH

    # base models
    base_models = []
    base_paths = a.get("final_base_models", [])
    import lightgbm as lgb
    import xgboost as xgb
    for p in base_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Base model path not found: {p}")
        try:
            # try LightGBM Booster
            m = joblib.load(p)
            base_models.append(m)
            continue
        except Exception:
            pass
        # try xgboost Booster
        try:
            bst = xgb.Booster()
            bst.load_model(p)
            base_models.append(bst)
            continue
        except Exception:
            pass
        # fallback
        base_models.append(joblib.load(p))
    loaded["base_models"] = base_models

    # meta
    if a.get("final_meta") and os.path.exists(a["final_meta"]):
        loaded["final_meta"] = joblib.load(a["final_meta"])
    else:
        loaded["final_meta"] = None

    return loaded

def predict_with_base_models(base_models: List[Any], feats_scaled: np.ndarray) -> np.ndarray:
    """
    Return (n_samples, n_models) probabilities array from each base model.
    """
    probs = []
    import lightgbm as lgb
    import xgboost as xgb
    for m in base_models:
        if isinstance(m, lgb.basic.Booster):
            p = m.predict(feats_scaled)
        elif isinstance(m, xgb.Booster):
            d = xgb.DMatrix(feats_scaled)
            # xgb.train keeps the trees grown after the best iteration; use the same
            # trees that were used when the test metrics were computed
            bi = getattr(m, "best_iteration", None)
            p = m.predict(d, iteration_range=(0, int(bi))) if bi else m.predict(d)
        elif hasattr(m, "predict_proba"):
            p = m.predict_proba(feats_scaled)[:, 1]
        else:
            raise RuntimeError("Unsupported base model type.")
        probs.append(p.reshape(-1, 1))
    return np.hstack(probs)

def ensemble_prob_from_models(base_models: List[Any], final_meta, feats_scaled: np.ndarray) -> np.ndarray:
    per_base = predict_with_base_models(base_models, feats_scaled)
    if final_meta is not None:
        p_meta = final_meta.predict_proba(per_base)[:, 1]
        return p_meta
    else:
        return per_base.mean(axis=1)

# ---------------- SURROGATE (for Grad-CAM) ----------------

class SurrogateLinear(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.lin(x)).view(-1)

def train_or_load_surrogate(
    surrogate_path: str,
    loaded_models: Dict[str, Any],
    device: torch.device,
    max_epochs: int = 200
) -> Optional[nn.Module]:
    """
    Use CNN_FEATURES_DIR pickles (features_cnn_train.pkl / val.pkl) to train a
    small surrogate mapping RAW pooled features -> ensemble prob.

    If surrogate_path exists, load it. Otherwise try to train.
    """
    if os.path.exists(surrogate_path):
        try:
            state = torch.load(surrogate_path, map_location=device)
            model = SurrogateLinear(state["in_dim"]).to(device)
            model.load_state_dict(state["state_dict"])
            model.eval()
            print("[Surrogate] Loaded from", surrogate_path)
            return model
        except Exception:
            print("[Surrogate] Failed to load existing surrogate, will try training.")

    val_pickle = os.path.join(CNN_FEATURES_DIR, "features_cnn_val.pkl")
    if not os.path.exists(val_pickle):
        print("[Surrogate] No val feature pickle found; Grad-CAM will be disabled.")
        return None

    print("[Surrogate] Training surrogate using saved RAW CNN pooled features.")
    def load_feat(path):
        d = joblib.load(path)
        if isinstance(d, dict):
            X = np.asarray(d.get("X"))
            y = np.asarray(d.get("y")) if d.get("y") is not None else None
            return X, y
        return np.asarray(d), None

    X_val_raw, _ = load_feat(val_pickle)
    train_pickle = os.path.join(CNN_FEATURES_DIR, "features_cnn_train.pkl")
    if os.path.exists(train_pickle):
        X_train_raw, _ = load_feat(train_pickle)
        if X_train_raw is not None:
            X_raw = np.vstack([X_train_raw, X_val_raw])
        else:
            X_raw = X_val_raw
    else:
        X_raw = X_val_raw

    if X_raw is None or X_raw.size == 0:
        print("[Surrogate] No raw features available; Grad-CAM will be disabled.")
        return None

    scaler = loaded_models["scaler"]
    pca = loaded_models["pca"]
    if scaler is not None:
        X_scaled = scaler.transform(X_raw)
    else:
        X_scaled = X_raw
    if pca is not None:
        X_scaled = pca.transform(X_scaled)

    targets = ensemble_prob_from_models(loaded_models["base_models"], loaded_models["final_meta"], X_scaled)
    X_input = X_raw  # surrogate input is raw pooled features (to keep gradient path)

    X_t = torch.from_numpy(X_input.astype(np.float32))
    y_t = torch.from_numpy(targets.astype(np.float32))
    model = SurrogateLinear(X_t.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-5)
    loss_fn = nn.BCELoss()
    n = X_t.shape[0]
    batch = 128
    epochs = 50 if n < 200 else min(max_epochs, 200)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i+batch]
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * xb.size(0)
        epoch_loss /= n
        if ep % 20 == 0:
            print(f"[Surrogate] ep {ep}/{epochs} loss={epoch_loss:.4f}")
    model.eval()
    try:
        torch.save({"in_dim": X_t.shape[1], "state_dict": model.state_dict()}, surrogate_path)
        print("[Surrogate] Saved to", surrogate_path)
    except Exception as e:
        print("[Surrogate] Warning: couldn't save surrogate:", e)
    return model

def gradcam_for_crop(
    backbone: EfficientNet,
    surrogate: nn.Module,
    pil_crop: Image.Image,
    tfm,
    device: torch.device
) -> np.ndarray:
    """
    Compute Grad-CAM for a crop.

    - backbone: EfficientNet
    - surrogate: small linear head mapping pooled features -> prob
    - returns heatmap (H_crop, W_crop) in [0,1]
    """
    backbone.eval()
    surrogate = surrogate.to(device)
    x = tfm(pil_crop).unsqueeze(0).to(device)
    x.requires_grad_(True)
    feats = backbone.extract_features(x)  # (1,C,Hf,Wf)
    pooled = F.adaptive_avg_pool2d(feats, (1, 1)).view(1, -1)  # (1,C)
    out = surrogate(pooled)  # (1,)

    backbone.zero_grad()
    surrogate.zero_grad()

    grads = torch.autograd.grad(out, feats, retain_graph=False, create_graph=False)[0]  # (1,C,Hf,Wf)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
    cam = (weights * feats).sum(dim=1, keepdim=True)  # (1,1,Hf,Wf)
    cam = F.relu(cam)
    cam_np = cam.detach().cpu().numpy()[0, 0]
    cam_np -= cam_np.min()
    if cam_np.max() > 1e-8:
        cam_np /= float(cam_np.max())
    Hc, Wc = pil_crop.height, pil_crop.width
    cam_up = cv2.resize(cam_np, (Wc, Hc), interpolation=cv2.INTER_LINEAR)
    return cam_up

# ---------------- FRCNN MODEL LOADING ----------------

def load_frcnn_model(weights_path: str, device: torch.device, num_classes: int = 2):
    """
    Load Faster R-CNN model for detection with your trained weights.
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"FRCNN weights not found: {weights_path}")

    # Use same architecture as training; weights=None because we'll load your finetuned checkpoint
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print("[INFO] Loaded Faster R-CNN from:", weights_path)
    return model

# ---------------- CORE INFERENCE UTILITIES ----------------

def classify_crops(
    crops: List[Image.Image],
    backbone: EfficientNet,
    tfm,
    loaded_models: Dict[str, Any],
    device: torch.device
) -> List[float]:
    """
    Given a list of PIL crops, return hybrid-ensemble probabilities for each (venomous prob).
    """
    if len(crops) == 0:
        return []

    scaler = loaded_models["scaler"]
    pca = loaded_models["pca"]
    base_models = loaded_models["base_models"]
    final_meta = loaded_models["final_meta"]
    calibrator = loaded_models["calibrator"]

    feats_list = []
    with torch.no_grad():
        for pil in crops:
            x = tfm(pil).unsqueeze(0).to(device)
            feats = backbone.extract_features(x)
            pooled = F.adaptive_avg_pool2d(feats, (1, 1)).view(1, -1).cpu().numpy()
            feats_list.append(pooled)
    X = np.vstack(feats_list)  # (N, C)

    feats_scaled = X
    if scaler is not None:
        feats_scaled = scaler.transform(feats_scaled)
    if pca is not None:
        feats_scaled = pca.transform(feats_scaled)

    probs_raw = ensemble_prob_from_models(base_models, final_meta, feats_scaled)
    probs_out = []
    for p in probs_raw:
        if calibrator is not None:
            try:
                pcal = float(calibrator.transform(np.atleast_1d(p))[0])
            except Exception:
                pcal = float(p)
        else:
            pcal = float(p)
        probs_out.append(pcal)
    return probs_out

# ---------------- MODE: IMAGE ----------------

def run_image_mode(
    image_path: str,
    frcnn_model,
    backbone,
    surrogate,
    tfm,
    loaded_models: Dict[str, Any],
    out_dir: str,
    device: torch.device,
    score_thresh: float,
):
    os.makedirs(out_dir, exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    img_tensor = transforms.functional.to_tensor(img).to(device)

    with torch.no_grad():
        out = frcnn_model([img_tensor])[0]

    boxes = out["boxes"].cpu().numpy()
    scores = out["scores"].cpu().numpy()

    keep = scores >= score_thresh
    boxes = boxes[keep]
    scores = scores[keep]

    # drop degenerate (zero-area) boxes
    valid = [(b, s) for b, s in zip(boxes, scores) if int(b[2]) > int(b[0]) and int(b[3]) > int(b[1])]
    boxes = np.array([b for b, _ in valid]).reshape(-1, 4)
    scores = np.array([s for _, s in valid])

    crops = []
    for (x1, y1, x2, y2) in boxes:
        x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
        crop = img.crop((x1i, y1i, x2i, y2i))
        crops.append(crop)

    probs = classify_crops(crops, backbone, tfm, loaded_models, device)
    ven_thresh = loaded_models.get("threshold", DEFAULT_VENOMOUS_THRESH)

    # Prepare output dirs
    ann_dir = os.path.join(out_dir, "annotated_images")
    heat_dir = os.path.join(out_dir, "heatmaps")
    logs_dir = os.path.join(out_dir, "logs")
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(heat_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # Annotate
    frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    detections_log = []

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    for i, (box, score, prob) in enumerate(zip(boxes, scores, probs)):
        x1, y1, x2, y2 = map(int, box)
        is_ven = prob >= ven_thresh
        label_str = "VENOMOUS" if is_ven else "NON-VENOMOUS"
        color = BOX_COLORS[i % len(BOX_COLORS)]

        # Draw box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        txt = f"Snake {i+1}: {label_str} ({prob:.3f})"
        cv2.putText(frame_bgr, txt, (x1, max(12, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Heatmap (always for image mode)
        heatmap_path = ""
        if surrogate is not None:
            try:
                cam_map = gradcam_for_crop(backbone, surrogate, crops[i], tfm, device)
                heat = (cam_map * 255).astype("uint8")
                heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
                heatmap_path = os.path.join(
                    heat_dir, f"{base_name}_snake{i+1}_heat.png"
                )
                cv2.imwrite(heatmap_path, heat_color)
            except Exception:
                heatmap_path = ""

        detections_log.append({
            "image": os.path.basename(image_path),
            "snake_idx": i+1,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "det_score": float(score),
            "venom_prob": float(prob),
            "label": label_str,
            "heatmap_path": heatmap_path,
        })

    # Save annotated image
    out_img_path = os.path.join(ann_dir, f"{base_name}_annotated.png")
    cv2.imwrite(out_img_path, frame_bgr)
    print("[IMAGE] Saved annotated image to:", out_img_path)

    # Save CSV
    df_det = pd.DataFrame(detections_log)
    csv_det_path = os.path.join(logs_dir, f"{base_name}_detections.csv")
    df_det.to_csv(csv_det_path, index=False)
    print("[IMAGE] Saved detections CSV to:", csv_det_path)

# ---------------- MODE: VIDEO / WEBCAM CORE LOOP ----------------

def process_video_stream(
    cap,
    mode: str,
    source_name: str,
    frcnn_model,
    backbone,
    surrogate,
    tfm,
    loaded_models: Dict[str, Any],
    out_dir: str,
    device: torch.device,
    score_thresh: float,
    xai_interval: int,
    write_video: bool,
    display: bool,
    frame_skip: int,
    resize_display: Optional[Tuple[int, int]],
):
    """
    Shared core for video file and webcam.
    """
    os.makedirs(out_dir, exist_ok=True)
    vid_dir = os.path.join(out_dir, "videos")
    heat_dir = os.path.join(out_dir, "heatmaps")
    logs_dir = os.path.join(out_dir, "logs")
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(heat_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_video_path = os.path.join(
            vid_dir, f"{mode}_{source_name}_annotated_{int(time.time())}.mp4"
        )
        writer = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H))
        print("[VIDEO] Writing annotated video to:", out_video_path)
    else:
        out_video_path = ""

    frame_logs = []
    det_logs = []
    ven_thresh = loaded_models.get("threshold", DEFAULT_VENOMOUS_THRESH)

    frame_idx = 0
    start_time = time.time()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_skip > 0 and (frame_idx % (frame_skip + 1)) != 0:
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        img_tensor = transforms.functional.to_tensor(img_pil).to(device)

        # FRCNN detection
        with torch.no_grad():
            out = frcnn_model([img_tensor])[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]

        crops = []
        for (x1, y1, x2, y2) in boxes:
            x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
            if x2i <= x1i or y2i <= y1i:
                continue
            crop = img_pil.crop((x1i, y1i, x2i, y2i))
            crops.append(crop)
        # Need mapping between boxes and crops; we assume 1:1 after filtering
        valid_boxes = []
        valid_scores = []
        if len(crops) > 0:
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
                if x2i <= x1i or y2i <= y1i:
                    continue
                valid_boxes.append((x1i, y1i, x2i, y2i))
                valid_scores.append(float(s))

        if len(valid_boxes) != len(crops):
            # Very unlikely, but just in case
            min_len = min(len(valid_boxes), len(crops))
            valid_boxes = valid_boxes[:min_len]
            valid_scores = valid_scores[:min_len]
            crops = crops[:min_len]

        probs = []
        if len(crops) > 0:
            probs = classify_crops(crops, backbone, tfm, loaded_models, device)

        # Annotate & optionally GradCAM
        num_snakes = len(valid_boxes)
        num_ven = 0
        max_prob = 0.0 if num_snakes > 0 else None

        for i, ((x1, y1, x2, y2), det_score, prob) in enumerate(zip(valid_boxes, valid_scores, probs)):
            is_ven = prob >= ven_thresh
            if is_ven:
                num_ven += 1
            if prob > max_prob:
                max_prob = prob

            label_str = "VENOMOUS" if is_ven else "NON-VENOMOUS"
            color = BOX_COLORS[i % len(BOX_COLORS)]

            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
            txt = f"S{i+1}: {label_str} ({prob:.3f})"
            cv2.putText(frame_bgr, txt, (x1, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            heatmap_path = ""
            # For video/webcam, only generate GradCAM every xai_interval frames
            if surrogate is not None and (frame_idx % max(1, xai_interval) == 0):
                try:
                    cam_map = gradcam_for_crop(backbone, surrogate, crops[i], tfm, device)
                    heat = (cam_map * 255).astype("uint8")
                    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
                    heatmap_path = os.path.join(
                        heat_dir,
                        f"{mode}_{source_name}_f{frame_idx:06d}_s{i+1}_heat.png"
                    )
                    cv2.imwrite(heatmap_path, heat_color)
                except Exception:
                    heatmap_path = ""

            det_logs.append({
                "mode": mode,
                "source": source_name,
                "frame": frame_idx,
                "snake_idx": i+1,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "det_score": float(det_score),
                "venom_prob": float(prob),
                "label": label_str,
                "heatmap_path": heatmap_path,
            })

        # Frame-level summary
        frame_logs.append({
            "mode": mode,
            "source": source_name,
            "frame": frame_idx,
            "time_s": time.time() - start_time,
            "n_snakes": num_snakes,
            "n_venomous": num_ven,
            "max_prob": None if max_prob is None else float(max_prob),
        })

        # Write video frame
        if writer is not None:
            writer.write(frame_bgr)

        # Display
        if display:
            disp = frame_bgr
            if resize_display is not None:
                disp = cv2.resize(disp, resize_display)
            cv2.imshow(f"Snake Detector ({mode}) - q to quit", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if display:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    # Save CSV logs
    ts = int(time.time())
    frames_csv = os.path.join(logs_dir, f"{mode}_{source_name}_frames_{ts}.csv")
    det_csv = os.path.join(logs_dir, f"{mode}_{source_name}_detections_{ts}.csv")
    pd.DataFrame(frame_logs).to_csv(frames_csv, index=False)
    pd.DataFrame(det_logs).to_csv(det_csv, index=False)
    print("[LOG] Saved frame log to:", frames_csv)
    print("[LOG] Saved detections log to:", det_csv)

# ---------------- MAIN & CLI ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, required=True,
                    choices=["image", "video", "webcam"],
                    help="Run mode: image / video / webcam")

    # common
    ap.add_argument("--frcnn-weights", type=str, default=DETECTOR_WEIGHTS,
                    help="Path to trained Faster R-CNN weights (.pth)")
    ap.add_argument("--artifacts", type=str, default=ARTIFACTS_JSON,
                    help="Path to hybrid ensemble artifacts JSON")
    ap.add_argument("--out-dir", type=str, default=OUTPUTS_DIR,
                    help="Output directory root")
    ap.add_argument("--device", type=str, default=DEFAULT_DEVICE,
                    help="cuda or cpu")
    ap.add_argument("--score-thresh", type=float, default=DEFAULT_DET_SCORE_THRESH,
                    help="Detection score threshold for FRCNN boxes")
    ap.add_argument("--xai-interval", type=int, default=DEFAULT_XAI_INTERVAL,
                    help="For video/webcam: compute Grad-CAM every N frames")
    ap.add_argument("--frame-skip", type=int, default=0,
                    help="Skip frames for speed (video/webcam). 0 = no skip")
    ap.add_argument("--resize", type=str, default="640x480",
                    help="Display resize WxH for video/webcam. Use '0' to disable resizing.")
    ap.add_argument("--no-display", dest="display", action="store_false",
                    help="Disable window display (useful for server/headless)")
    ap.set_defaults(display=True)
    ap.add_argument("--write-video", action="store_true",
                    help="For video/webcam: save annotated video")

    # image mode
    ap.add_argument("--image", type=str,
                    help="Path to a single image OR a folder of images (mode=image)")

    # video mode
    ap.add_argument("--video", type=str,
                    help="Path to a video file (mode=video)")

    # webcam mode
    ap.add_argument("--cam-index", type=int, default=0,
                    help="Webcam index (mode=webcam)")

    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("[INFO] Using device:", device)

    # Load ensemble artifacts
    loaded_models = load_artifacts(args.artifacts)
    print(f"[INFO] Loaded hybrid ensemble with {len(loaded_models['base_models'])} base models.")
    print(f"[INFO] Venomous threshold: {loaded_models.get('threshold', DEFAULT_VENOMOUS_THRESH):.3f}")

    # Load EfficientNet backbone
    backbone = load_backbone(IMAGE_BACKBONE_NAME, device)
    tfm = make_transform(IMAGE_SIZE)

    # Surrogate for Grad-CAM
    surrogate = train_or_load_surrogate(SURROGATE_PATH, loaded_models, device)

    # Load Faster R-CNN
    frcnn_model = load_frcnn_model(args.frcnn_weights, device)

    # Parse resize
    resize_display = None
    if args.resize and args.resize != "0":
        try:
            rx, ry = map(int, args.resize.lower().split("x"))
            resize_display = (rx, ry)
        except Exception:
            resize_display = (640, 480)

    # Run mode
    if args.mode == "image":
        if not args.image:
            raise ValueError("--image must be provided for mode=image")
        if os.path.isdir(args.image):
            # folder
            img_files = []
            for fn in os.listdir(args.image):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    img_files.append(os.path.join(args.image, fn))
            img_files.sort()
            print(f"[IMAGE] Found {len(img_files)} images in folder.")
            for path in img_files:
                print("[IMAGE] Processing:", path)
                run_image_mode(
                    image_path=path,
                    frcnn_model=frcnn_model,
                    backbone=backbone,
                    surrogate=surrogate,
                    tfm=tfm,
                    loaded_models=loaded_models,
                    out_dir=args.out_dir,
                    device=device,
                    score_thresh=args.score_thresh,
                )
        else:
            # single image
            run_image_mode(
                image_path=args.image,
                frcnn_model=frcnn_model,
                backbone=backbone,
                surrogate=surrogate,
                tfm=tfm,
                loaded_models=loaded_models,
                out_dir=args.out_dir,
                device=device,
                score_thresh=args.score_thresh,
            )

    elif args.mode == "video":
        if not args.video:
            raise ValueError("--video must be provided for mode=video")
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.video}")
        source_name = os.path.splitext(os.path.basename(args.video))[0]
        process_video_stream(
            cap=cap,
            mode="video",
            source_name=source_name,
            frcnn_model=frcnn_model,
            backbone=backbone,
            surrogate=surrogate,
            tfm=tfm,
            loaded_models=loaded_models,
            out_dir=args.out_dir,
            device=device,
            score_thresh=args.score_thresh,
            xai_interval=args.xai_interval,
            write_video=args.write_video,
            display=args.display,
            frame_skip=args.frame_skip,
            resize_display=resize_display,
        )

    elif args.mode == "webcam":
        cap = cv2.VideoCapture(args.cam_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index: {args.cam_index}")
        source_name = f"cam{args.cam_index}"
        process_video_stream(
            cap=cap,
            mode="webcam",
            source_name=source_name,
            frcnn_model=frcnn_model,
            backbone=backbone,
            surrogate=surrogate,
            tfm=tfm,
            loaded_models=loaded_models,
            out_dir=args.out_dir,
            device=device,
            score_thresh=args.score_thresh,
            xai_interval=args.xai_interval,
            write_video=args.write_video,
            display=args.display,
            frame_skip=args.frame_skip,
            resize_display=resize_display,
        )
    else:
        raise ValueError("Unknown mode:", args.mode)


if __name__ == "__main__":
    main()
