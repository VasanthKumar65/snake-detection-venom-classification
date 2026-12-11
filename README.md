# Real-Time Snake Detection and Venomous / Non-Venomous Classification Using Faster R-CNN and an IGWO-Optimized Hybrid Ensemble

Detects snakes in images, videos and webcam streams, and classifies each detected snake as
**VENOMOUS** or **NON-VENOMOUS**, with Grad-CAM heatmaps for explainability.

**Pipeline:** Faster R-CNN (ResNet50-FPN) detects snakes → each crop goes through an EfficientNet-B3
feature extractor → a hybrid stacking ensemble (LightGBM + XGBoost + ExtraTrees, hyper-parameters tuned
with IGWO, logistic-regression meta-learner, isotonic calibration) gives the venom probability.

<p align="center">
  <img src="docs/inference_workflow.png" alt="Inference workflow" width="650">
</p>

| Resource | Link |
|---|---|
| Project report (PDF) | [docs/ML_project_report.pdf](docs/ML_project_report.pdf) |
| Dataset (Kaggle) | [classification snake species — nikhilshingadiya/sample-0](https://www.kaggle.com/datasets/nikhilshingadiya/sample-0) |
| Original source | [SnakeCLEF 2021 (LINDAT)](http://hdl.handle.net/20.500.12800/1-4773) |
| Flow diagrams | [System](docs/system_flow.png) · [Training](docs/training_flow.png) · [Inference](docs/inference_workflow.png) |

**Authors:** Vasanth Kumar Reddy P, Byri Hanish, Tammineedi Navaneeth
(Dept. of CSE, Amrita School of Engineering, Bengaluru)

---

## Folder structure

```
snake-detection-venom-classification/
├── src/                      All runnable code (run from the project root)
│   ├── config.py             Every path in the project, in one place
│   ├── 00_prepare_dataset.py Merge the Kaggle folders into data/Images/
│   ├── 01_validate_data.py   Remove missing / corrupted images
│   ├── 02_split_data.py      Stratified 70/15/15 train / val / test split
│   ├── 03_extract_cnn_features.py   EfficientNet-B3 features (+ minority-class augmentation)
│   ├── 04_train_classifier.py       IGWO-tuned LGB + XGB + ET stacking ensemble
│   ├── 05_annotate_images.py        Bounding-box annotation tool (OpenCV)
│   ├── 06_annotations_to_coco.py    Per-image JSON → COCO JSON
│   ├── 07_train_detector.py         Faster R-CNN snake detector
│   ├── 08_train_species.py          (Extension) hierarchical family/genus/species model
│   ├── predict_image.py      Quick venom prediction for one image (no detector)
│   ├── pipeline.py           Full detect + classify + Grad-CAM (image / video / webcam)
│   └── app.py                Gradio web UI on top of pipeline.py
├── data/
│   ├── Images/               41,250 snake images (SnakeCLEF-2021 subset)
│   ├── raw/                  Original labelled CSV
│   ├── snake_dataset_clean.csv
│   ├── splits/               train / val / test CSVs
│   ├── annotations/          10,356 per-image bounding-box JSONs
│   ├── coco_snake_annotated.json
│   └── stats/                Species sample counts per split
├── features/cnn/             Extracted EfficientNet-B3 features (train / val / test)
├── models/
│   ├── classifier/           Final ensemble + artifacts_hybrid_mix3_et.json
│   ├── detector/             frcnn_snake_best.pth
│   ├── species/              Hierarchical species model + label encoders
│   └── surrogate_linear_head.pth    Used for Grad-CAM
├── reports/classifier/       ROC / PR curves, confusion matrix, training curves
├── outputs/                  Annotated images, videos, heatmaps, CSV logs
├── docs/                     Project report PDF + system, training and inference flow diagrams
└── experiments/              Earlier approaches, kept for reference (not used by the final system)
```

---

## Setup

```powershell
python -m venv snake_env
snake_env\Scripts\activate
pip install -r requirements.txt
```

For GPU, install the CUDA build of PyTorch from https://pytorch.org first.

### Large files (not stored in Git)

The repository holds code, CSVs, splits, bounding-box annotations, reports and docs.
Everything large is rebuilt from the dataset:

| Path | How to get it |
|---|---|
| `data/Images/` | Download from Kaggle, then run `src/00_prepare_dataset.py` (see Dataset) |
| `features/cnn/` | `python src/03_extract_cnn_features.py` |
| `models/classifier/` | `python src/04_train_classifier.py` |
| `models/detector/` | `python src/07_train_detector.py` (stage 1 + 2, see Training) |
| `models/species/` | `python src/08_train_species.py` (optional) |
| `models/surrogate_linear_head.pth` | Created automatically on the first run of `pipeline.py` |

---

## How to run

All commands are run from the project root. Every path has a default in `src/config.py`,
so arguments are only needed to override them.

### Inference

| Task | Command |
|---|---|
| Web UI | `python src/app.py` |
| Single image (detect + classify) | `python src/pipeline.py --mode image --image path\to\snake.jpg` |
| Video file | `python src/pipeline.py --mode video --video path\to\video.mp4 --write-video --no-display` |
| Webcam (real time) | `python src/pipeline.py --mode webcam --cam-index 0 --write-video --frame-skip 1 --xai-interval 10` |
| Quick classify (no detector) | `python src/predict_image.py --img path\to\snake.jpg` |

Results are written to `outputs/` (`annotated_images/`, `heatmaps/`, `logs/`, `videos/`).
Use `--device cpu` if no GPU is available.

### Training (full pipeline, in order)

| Step | Command | Output |
|---|---|---|
| 0. Prepare dataset | `python src/00_prepare_dataset.py --src path\to\sample_0` | `data/Images/`, `data/raw/` |
| 1. Validate images | `python src/01_validate_data.py` | `data/snake_dataset_clean.csv` |
| 2. Split data | `python src/02_split_data.py` | `data/splits/*.csv` |
| 3. CNN features | `python src/03_extract_cnn_features.py` | `features/cnn/*.pkl` |
| 4. Classifier | `python src/04_train_classifier.py` | `models/classifier/`, `reports/classifier/` |
| 5. Annotate boxes | `python src/05_annotate_images.py` | `data/annotations/` |
| 6. Build COCO file | `python src/06_annotations_to_coco.py` | `data/coco_snake_annotated.json` |
| 7a. Detector, stage 1 | `python src/07_train_detector.py --epochs 6 --amp --freeze-backbone --out outputs/frcnn_stage1` | frozen-backbone warm-up |
| 7b. Detector, stage 2 | `python src/07_train_detector.py --epochs 8 --amp --resume outputs/frcnn_stage1/frcnn_snake_best.pth --out outputs/frcnn_stage2` | copy `frcnn_snake_best.pth` to `models/detector/` |
| 8. Species (optional) | `python src/08_train_species.py` | `models/species/` |

---

## Results (venom classifier, held-out test set, 6,188 images)

| Metric | Value |
|---|---|
| Accuracy | 0.812 |
| Precision (venomous) | 0.767 |
| Recall (venomous) | 0.669 |
| F1 (venomous) | 0.714 |
| ROC-AUC | 0.885 |
| PR-AUC | 0.820 |
| Decision threshold | 0.38 (tuned on validation F1) |

Confusion matrix (test): TN 3571, FP 442, FN 721, TP 1454.

Species extension (test): family accuracy 0.853, genus 0.641, species 0.535.

### Note on these results

The results above come from an earlier version of the training code. Two issues were
fixed afterwards, so a fresh training run will give somewhat different numbers:

1. **Feature extractor.** Features used to be extracted with TensorFlow/Keras
   EfficientNetB3 at 300×300, while inference uses PyTorch `efficientnet-b3` at 224×224.
   `03_extract_cnn_features.py` now uses the same backbone and preprocessing as inference.
2. **Validation leakage.** The final base models were trained on train + validation, and the
   meta-learner, calibrator and threshold were then fitted on that same validation data
   (hence the unrealistic validation F1 of 0.976). They are now trained on the train split only.

The test set was never used for training or tuning, so the test metrics above are valid
for that earlier model.

Plots: `reports/classifier/`.

---

## Dataset

**Source:** Kaggle, *classification snake species* by Nikhil Shingadiya:
https://www.kaggle.com/datasets/nikhilshingadiya/sample-0 (6.59 GB, licence listed as "Unknown").
It is a subset of the **SnakeCLEF 2021** dataset (Picek et al., BSD 3-Clause licence,
http://hdl.handle.net/20.500.12800/1-4773).

Kaggle download layout:

| Item | Contents |
|---|---|
| `sample_0/Non-venom_0/` | ~26.8k images (**mixed** venomous + non-venomous) |
| `sample_0/Venom_0/` | ~14.5k images (**mixed** venomous + non-venomous) |
| `sample_0/sample_0_venom_nonvenom.csv` | 13 columns: `binomial`, `country`, `continent`, `genus`, `family`, `UUID`, `source`, `subset`, `class_id`, `image_path`, `snake_sub_family`, `poisonous`, `uuid_image` |

| Item | Value |
|---|---|
| Images | 41,250 (26,750 non-venomous, 14,500 venomous) |
| Label | `poisonous` column in `sample_0_venom_nonvenom.csv` (1 = venomous, 0 = non-venomous) |
| Metadata | Species (`binomial`), genus, family, country, continent |
| Bounding boxes | 10,356 images annotated in this project (`data/annotations/`, `data/coco_snake_annotated.json`) |

> **Note:** the download has two folders, `Venom_0` and `Non-venom_0`, but **both contain a mix of
> venomous and non-venomous snakes**. The folder names are not labels. `src/00_prepare_dataset.py`
> merges both folders into `data/Images/`, and every script takes the label from the CSV only.

### Getting the images

1. Download the dataset from the Kaggle link above (Kaggle account needed) and extract the zip.
   Or use the Kaggle CLI: `kaggle datasets download -d nikhilshingadiya/sample-0 --unzip`.
2. Merge the folders into the project:
   ```powershell
   python src/00_prepare_dataset.py --src "path\to\sample_0"
   ```
   It copies both image folders into `data/Images/`, copies the CSV to `data/raw/`, and checks
   that all 41,250 listed images are present. Add `--move` to move instead of copy.
