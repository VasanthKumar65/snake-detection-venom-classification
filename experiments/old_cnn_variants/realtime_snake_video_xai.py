"""
realtime_snake_video_stable.py

Lightweight real-time or video inference for snake VENOMOUS / NON-VENOMOUS classification
using the trained hybrid ensemble (LightGBM, XGBoost, ExtraTrees + optional meta).

Optimized for laptops:
 - Frame skipping for speed
 - Temporal smoothing (rolling average)
 - N-frame consensus for stable predictions
 - No real-time XAI (optional post-analysis only)
 - Optionally writes annotated output video
"""

import os, cv2, json, joblib, time, argparse, torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from efficientnet_pytorch import EfficientNet

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
OUT_DIR = os.path.join(BASE_DIR, "realtime_outputs")
ARTIFACTS_PATH = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\cnn_ml_model_output_hybrid_mix3_et\artifacts_hybrid_mix3_et.json"

DEFAULT_VIDEO_SOURCE = 0  # 0 = webcam
IMAGE_BACKBONE_NAME = "efficientnet-b3"
IMAGE_SIZE = 224

FRAME_SKIP = 2           # process every 3rd frame
SMOOTH_WINDOW = 10       # rolling average window
CONSENSUS_FRAMES = 5     # label must stay consistent for N frames before switching
RESIZE_FOR_SPEED = (640, 480)
SHOW_WINDOW = False       # disable display (only saves annotated output)

# ---------------- FUNCTIONS ----------------
def load_backbone(model_name, device):
    model = EfficientNet.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model

def make_transform():
    return transforms.Compose([
        transforms.Resize(max(IMAGE_SIZE, 256)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def extract_features(backbone, pil_img, tfm, device):
    x = tfm(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = backbone.extract_features(x)
        pooled = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1))
        vec = pooled.view(pooled.size(0), -1).cpu().numpy()
    return vec

def load_models(artifacts_path):
    with open(artifacts_path, "r") as f:
        a = json.load(f)
    scaler = joblib.load(a["scaler"]) if "scaler" in a else None
    pca = joblib.load(a["pca"]) if a.get("pca") else None
    calibrator = joblib.load(a["calibrator"]) if a.get("calibrator") else None
    threshold = 0.5
    if a.get("threshold_info") and os.path.exists(a["threshold_info"]):
        with open(a["threshold_info"], "r") as f:
            threshold = json.load(f)["best_threshold"]
    base_models = []
    import lightgbm as lgb, xgboost as xgb
    for p in a["final_base_models"]:
        try:
            if p.endswith(".model"):
                bst = xgb.Booster()
                bst.load_model(p)
                base_models.append(bst)
            else:
                base_models.append(joblib.load(p))
        except Exception:
            base_models.append(joblib.load(p))
    final_meta = joblib.load(a["final_meta"]) if a.get("final_meta") and os.path.exists(a["final_meta"]) else None
    return scaler, pca, calibrator, threshold, base_models, final_meta

def predict_ensemble(base_models, feats_scaled):
    import lightgbm as lgb, xgboost as xgb
    probs = []
    for m in base_models:
        if isinstance(m, lgb.basic.Booster):
            p = m.predict(feats_scaled)
        elif isinstance(m, xgb.Booster):
            d = xgb.DMatrix(feats_scaled)
            p = m.predict(d)
        else:
            p = m.predict_proba(feats_scaled)[:, 1]
        probs.append(p.reshape(-1, 1))
    return np.hstack(probs).mean(axis=1)

# ---------------- MAIN ----------------
def run_video(video_source=DEFAULT_VIDEO_SOURCE,
              artifacts_path=ARTIFACTS_PATH,
              out_dir=OUT_DIR,
              use_final_meta=True,
              device="cuda" if torch.cuda.is_available() else "cpu",
              write_output=True):

    os.makedirs(out_dir, exist_ok=True)
    scaler, pca, calibrator, threshold, base_models, final_meta = load_models(artifacts_path)
    backbone = load_backbone(IMAGE_BACKBONE_NAME, device)
    tfm = make_transform()
    print(f"Loaded {len(base_models)} models. Using device: {device}")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    if write_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(out_dir, f"snake_realtime_output_{int(time.time())}.mp4")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        print("Saving output video to:", out_path)
    else:
        writer = None

    prob_buffer = []
    stable_label = None
    label_streak = 0
    csv_log = []
    frame_no = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        if frame_no % (FRAME_SKIP + 1) != 0:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        feats = extract_features(backbone, pil, tfm, device)
        feats_s = scaler.transform(feats) if scaler else feats
        if pca is not None:
            feats_s = pca.transform(feats_s)

        prob_raw = predict_ensemble(base_models, feats_s)[0]
        if calibrator is not None:
            prob_cal = calibrator.transform(np.atleast_1d(prob_raw))[0]
        else:
            prob_cal = prob_raw

        # Rolling average smoothing
        prob_buffer.append(prob_cal)
        if len(prob_buffer) > SMOOTH_WINDOW:
            prob_buffer.pop(0)
        stable_prob = np.mean(prob_buffer)
        label = int(stable_prob >= threshold)

        # Consensus enforcement
        if stable_label == label:
            label_streak += 1
        else:
            label_streak = 0
            stable_label = label

        show_label = None
        if label_streak >= CONSENSUS_FRAMES:
            show_label = "VENOMOUS" if label == 1 else "NON-VENOMOUS"

        # annotate frame
        if show_label:
            txt = f"{show_label} ({stable_prob:.3f})"
            color = (0, 0, 255) if label == 1 else (0, 255, 0)
            cv2.putText(frame, txt, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        else:
            cv2.putText(frame, f"Analyzing...", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if RESIZE_FOR_SPEED:
            disp = cv2.resize(frame, RESIZE_FOR_SPEED)
        else:
            disp = frame

        if SHOW_WINDOW:
            cv2.imshow("Snake Detector (q to quit)", disp)

        if writer:
            writer.write(frame)

        csv_log.append({
            "frame": frame_no,
            "time_s": time.time() - start,
            "prob": float(stable_prob),
            "label": int(label),
            "final_label": show_label or "Pending"
        })

        if SHOW_WINDOW:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    df = pd.DataFrame(csv_log)
    csv_path = os.path.join(out_dir, f"snake_realtime_log_{int(time.time())}.csv")
    df.to_csv(csv_path, index=False)
    print("Saved frame log to:", csv_path)
    print("Done ✅")

# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None, help="Video file path or leave empty for webcam (0)")
    parser.add_argument("--artifacts", type=str, default=ARTIFACTS_PATH, help="Path to artifacts JSON")
    parser.add_argument("--out", type=str, default=OUT_DIR, help="Output folder")
    args = parser.parse_args()

    video_src = int(args.video) if (args.video and args.video.isdigit()) else (args.video or 0)
    run_video(video_source=video_src, artifacts_path=args.artifacts, out_dir=args.out)
