#!/usr/bin/env python3
"""
snake_ui.py

Simple web UI (Gradio) for the snake detection + venomous classification pipeline.

Back-end:
 - Faster R-CNN snake detector (frcnn_snake_best.pth)
 - EfficientNet-B3 + hybrid ensemble (artifacts_hybrid_mix3_et.json)
 - realtime_snake_frcnn_pipeline.py

Modes:
 1) Image: single image (bounding boxes + VENOMOUS/NON-VENOMOUS + heatmaps)
 2) Video: offline processing of video (annotated video + CSV + heatmaps)
 3) Webcam: real-time detection (OpenCV window) + offline outputs
"""

import os
import sys
import time
import glob
import subprocess
from typing import Optional, Tuple

import gradio as gr

# ---------------- CONFIG: EDIT HERE IF NEEDED ----------------

from config import ARTIFACTS_JSON, DETECTOR_WEIGHTS as FRCNN_WEIGHTS, OUTPUTS_DIR

PIPELINE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py")
OUT_DIR = os.path.join(OUTPUTS_DIR, "ui")

# default common options
DEFAULT_DEVICE = "cuda"
DEFAULT_SCORE_THRESH = 0.5
DEFAULT_XAI_INTERVAL = 8
DEFAULT_FRAME_SKIP = 0
DEFAULT_RESIZE = "640x480"

# ---------------- SMALL HELPERS ----------------

def _ensure_paths_ok() -> str:
    msgs = []
    if not os.path.exists(PIPELINE_SCRIPT):
        msgs.append(f"[ERROR] Pipeline script not found: {PIPELINE_SCRIPT}")
    if not os.path.exists(FRCNN_WEIGHTS):
        msgs.append(f"[ERROR] Faster R-CNN weights not found: {FRCNN_WEIGHTS}")
    if not os.path.exists(ARTIFACTS_JSON):
        msgs.append(f"[ERROR] Artifacts JSON not found: {ARTIFACTS_JSON}")
    os.makedirs(OUT_DIR, exist_ok=True)

    if msgs:
        return "\n".join(msgs)
    else:
        return "[OK] All required paths found."


def _run_subprocess(cmd: list) -> Tuple[bool, str]:
    """
    Run a Python subprocess and capture output.
    Returns (success, joined_stdout_stderr)
    """
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        success = (result.returncode == 0)
        return success, result.stdout
    except Exception as e:
        return False, f"[EXCEPTION] {e}"


def _latest_file(pattern: str) -> Optional[str]:
    """
    Return latest file matching glob pattern, or None.
    """
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=os.path.getmtime)
    return files[-1]


# ---------------- IMAGE MODE BACKEND ----------------

def image_interface(image_file) -> Tuple[Optional[str], str]:
    """
    Gradio callback for image mode.
    image_file will be a filepath string from gr.Image(type="filepath").
    Returns:
      - annotated_image_path (for display)
      - info_text
    """
    if image_file is None or not isinstance(image_file, str) or not os.path.exists(image_file):
        return None, "[ERROR] Please upload a valid image file."

    path_check_msg = _ensure_paths_ok()
    if "[ERROR]" in path_check_msg:
        return None, path_check_msg

    # Run pipeline in image mode
    cmd = [
        sys.executable,
        PIPELINE_SCRIPT,
        "--mode", "image",
        "--frcnn-weights", FRCNN_WEIGHTS,
        "--artifacts", ARTIFACTS_JSON,
        "--out-dir", OUT_DIR,
        "--device", DEFAULT_DEVICE,
        "--score-thresh", str(DEFAULT_SCORE_THRESH),
        "--xai-interval", str(DEFAULT_XAI_INTERVAL),
        "--image", image_file,
    ]

    ok, out_text = _run_subprocess(cmd)

    # The pipeline writes annotated image to:
    # OUT_DIR/annotated_images/<basename>_annotated.png
    base_name = os.path.splitext(os.path.basename(image_file))[0]
    annotated_path = os.path.join(
        OUT_DIR, "annotated_images", f"{base_name}_annotated.png"
    )
    detections_csv = os.path.join(
        OUT_DIR, "logs", f"{base_name}_detections.csv"
    )

    info_lines = [
        path_check_msg,
        "",
        "--- PIPELINE OUTPUT ---",
        out_text,
        "",
        "--- GENERATED FILES (expected) ---",
        f"Annotated image: {annotated_path if os.path.exists(annotated_path) else '(not found)'}",
        f"Detections CSV: {detections_csv if os.path.exists(detections_csv) else '(not found)'}",
    ]
    info = "\n".join(info_lines)

    if not ok:
        # Return info, but still try to show annotated image if it exists
        ann_for_display = annotated_path if os.path.exists(annotated_path) else None
        return ann_for_display, "[PIPELINE ERROR]\n" + info

    return (annotated_path if os.path.exists(annotated_path) else None), info


# ---------------- VIDEO MODE BACKEND ----------------

def video_interface(video_file) -> Tuple[Optional[str], str]:
    """
    Gradio callback for video mode.
    video_file is a filepath string from gr.Video().
    Returns:
      - annotated_video_path (for display)
      - info_text
    """
    if video_file is None or not isinstance(video_file, str) or not os.path.exists(video_file):
        return None, "[ERROR] Please upload a valid video file."

    path_check_msg = _ensure_paths_ok()
    if "[ERROR]" in path_check_msg:
        return None, path_check_msg

    source_name = os.path.splitext(os.path.basename(video_file))[0]

    cmd = [
        sys.executable,
        PIPELINE_SCRIPT,
        "--mode", "video",
        "--frcnn-weights", FRCNN_WEIGHTS,
        "--artifacts", ARTIFACTS_JSON,
        "--out-dir", OUT_DIR,
        "--device", DEFAULT_DEVICE,
        "--score-thresh", str(DEFAULT_SCORE_THRESH),
        "--xai-interval", str(DEFAULT_XAI_INTERVAL),
        "--frame-skip", str(DEFAULT_FRAME_SKIP),
        "--resize", DEFAULT_RESIZE,
        "--video", video_file,
        "--write-video",
        "--no-display",  # we don't want OpenCV windows in web mode
    ]

    ok, out_text = _run_subprocess(cmd)

    # The pipeline writes annotated video to something like:
    # OUT_DIR/videos/video_<source_name>_annotated_<timestamp>.mp4
    videos_dir = os.path.join(OUT_DIR, "videos")
    logs_dir = os.path.join(OUT_DIR, "logs")

    video_pattern = os.path.join(
        videos_dir, f"video_{source_name}_annotated_*.mp4"
    )
    frames_csv_pattern = os.path.join(
        logs_dir, f"video_{source_name}_frames_*.csv"
    )
    det_csv_pattern = os.path.join(
        logs_dir, f"video_{source_name}_detections_*.csv"
    )

    annotated_video = _latest_file(video_pattern)
    frames_csv = _latest_file(frames_csv_pattern)
    det_csv = _latest_file(det_csv_pattern)

    info_lines = [
        path_check_msg,
        "",
        "--- PIPELINE OUTPUT ---",
        out_text,
        "",
        "--- GENERATED FILES (latest) ---",
        f"Annotated video: {annotated_video if annotated_video else '(not found)'}",
        f"Frames log CSV: {frames_csv if frames_csv else '(not found)'}",
        f"Detections CSV: {det_csv if det_csv else '(not found)'}",
    ]
    info = "\n".join(info_lines)

    if not ok:
        return annotated_video, "[PIPELINE ERROR]\n" + info

    return annotated_video, info


# ---------------- WEBCAM MODE BACKEND ----------------

def webcam_interface() -> str:
    """
    Gradio callback to start webcam pipeline.
    This will open an OpenCV window in real-time and write outputs to OUT_DIR.
    We just return a text message with info and latest files.
    """
    path_check_msg = _ensure_paths_ok()
    if "[ERROR]" in path_check_msg:
        return path_check_msg

    source_name = "cam0"
    cmd = [
        sys.executable,
        PIPELINE_SCRIPT,
        "--mode", "webcam",
        "--frcnn-weights", FRCNN_WEIGHTS,
        "--artifacts", ARTIFACTS_JSON,
        "--out-dir", OUT_DIR,
        "--device", DEFAULT_DEVICE,
        "--score-thresh", str(DEFAULT_SCORE_THRESH),
        "--xai-interval", str(DEFAULT_XAI_INTERVAL),
        "--frame-skip", "2",
        "--resize", DEFAULT_RESIZE,
        "--write-video",
        # NOTE: we do NOT pass --no-display so that OpenCV window appears for real-time.
    ]

    ok, out_text = _run_subprocess(cmd)

    videos_dir = os.path.join(OUT_DIR, "videos")
    logs_dir = os.path.join(OUT_DIR, "logs")

    video_pattern = os.path.join(
        videos_dir, f"webcam_{source_name}_annotated_*.mp4"
    )
    frames_csv_pattern = os.path.join(
        logs_dir, f"webcam_{source_name}_frames_*.csv"
    )
    det_csv_pattern = os.path.join(
        logs_dir, f"webcam_{source_name}_detections_*.csv"
    )

    annotated_video = _latest_file(video_pattern)
    frames_csv = _latest_file(frames_csv_pattern)
    det_csv = _latest_file(det_csv_pattern)

    info_lines = [
        path_check_msg,
        "",
        "Started webcam pipeline. An OpenCV window should have appeared.",
        "Press 'q' in that window to stop capture.",
        "",
        "--- PIPELINE OUTPUT ---",
        out_text,
        "",
        "--- GENERATED FILES (latest) ---",
        f"Annotated webcam video: {annotated_video if annotated_video else '(not found yet)'}",
        f"Frames log CSV: {frames_csv if frames_csv else '(not found yet)'}",
        f"Detections CSV: {det_csv if det_csv else '(not found yet)'}",
    ]
    info = "\n".join(info_lines)

    if not ok:
        info = "[PIPELINE ERROR]\n" + info

    return info


# ---------------- BUILD GRADIO UI ----------------

def build_ui():
    with gr.Blocks(title="Snake Detection & Classification UI") as demo:
        gr.Markdown(
            """
            # 🐍 Snake Detection & Venom Classification UI

            This interface uses:
            - Faster R-CNN (snake detector)
            - EfficientNet-B3 + hybrid ensemble (VENOMOUS / NON-VENOMOUS)
            - Optional Grad-CAM heatmaps for explainability

            Output files are saved under:
            `outputs/ui/`
            """
        )

        with gr.Tab("Image Mode"):
            gr.Markdown("### Upload a snake image")
            img_in = gr.Image(type="filepath", label="Input Image")
            img_out = gr.Image(type="filepath", label="Annotated Output Image")
            info_out_img = gr.Textbox(label="Run Info / Paths", lines=10)

            img_btn = gr.Button("Run Image Pipeline")
            img_btn.click(
                fn=image_interface,
                inputs=img_in,
                outputs=[img_out, info_out_img],
            )

        with gr.Tab("Video Mode"):
            gr.Markdown("### Upload a snake video (offline processing)")
            # IMPORTANT: no 'type' argument here for your Gradio version
            vid_in = gr.Video(label="Input Video")
            vid_out = gr.Video(label="Annotated Output Video")
            info_out_vid = gr.Textbox(label="Run Info / Paths", lines=10)

            vid_btn = gr.Button("Run Video Pipeline")
            vid_btn.click(
                fn=video_interface,
                inputs=vid_in,
                outputs=[vid_out, info_out_vid],
            )

        with gr.Tab("Webcam Mode"):
            gr.Markdown(
                "### Run real-time detection from webcam (OpenCV window)\n"
                "- When you click the button, an OpenCV window will open.\n"
                "- Press 'q' in that window to stop.\n"
                "- Outputs (video + CSVs) will be saved in `outputs/ui/`."
            )
            info_out_cam = gr.Textbox(label="Webcam Status / Logs / Paths", lines=15)
            cam_btn = gr.Button("Start Webcam Pipeline")
            cam_btn.click(
                fn=webcam_interface,
                inputs=None,
                outputs=info_out_cam,
            )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, share=False)
