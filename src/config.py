"""
Central path configuration for the Snake Detection & Venom Classification project.

All paths are relative to the project root, so the project works from any
location / machine. Every script in src/ imports its paths from here.
"""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- Data ----------------
DATA_DIR        = os.path.join(ROOT_DIR, "data")
IMAGES_DIR      = os.path.join(DATA_DIR, "Images")
RAW_CSV         = os.path.join(DATA_DIR, "raw", "sample_0_venom_nonvenom.csv")
CLEAN_CSV       = os.path.join(DATA_DIR, "snake_dataset_clean.csv")
CORRUPTED_CSV   = os.path.join(DATA_DIR, "corrupted_images.csv")
SPLITS_DIR      = os.path.join(DATA_DIR, "splits")
TRAIN_CSV       = os.path.join(SPLITS_DIR, "train_split.csv")
VAL_CSV         = os.path.join(SPLITS_DIR, "val_split.csv")
TEST_CSV        = os.path.join(SPLITS_DIR, "test_split.csv")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "annotations")
COCO_JSON       = os.path.join(DATA_DIR, "coco_snake_annotated.json")

# ---------------- Features ----------------
CNN_FEATURES_DIR = os.path.join(ROOT_DIR, "features", "cnn")

# ---------------- Models ----------------
MODELS_DIR       = os.path.join(ROOT_DIR, "models")
CLASSIFIER_DIR   = os.path.join(MODELS_DIR, "classifier")
ARTIFACTS_JSON   = os.path.join(CLASSIFIER_DIR, "artifacts_hybrid_mix3_et.json")
DETECTOR_DIR     = os.path.join(MODELS_DIR, "detector")
DETECTOR_WEIGHTS = os.path.join(DETECTOR_DIR, "frcnn_snake_best.pth")
SPECIES_DIR      = os.path.join(MODELS_DIR, "species")
SURROGATE_PATH   = os.path.join(MODELS_DIR, "surrogate_linear_head.pth")

# ---------------- Reports & outputs ----------------
REPORTS_DIR            = os.path.join(ROOT_DIR, "reports")
CLASSIFIER_REPORTS_DIR = os.path.join(REPORTS_DIR, "classifier")
OUTPUTS_DIR            = os.path.join(ROOT_DIR, "outputs")


def resolve_artifact_path(path, artifacts_json):
    """Artifact JSON stores file names relative to its own folder; resolve to a full path.
    Absolute paths (old-style JSON) are kept as they are."""
    if path is None or os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.abspath(artifacts_json)), path)
