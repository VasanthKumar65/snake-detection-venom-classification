# Experiments (archived)

Earlier approaches, kept for reference and for comparison in the report.
**Not used by the final system.** Paths inside these scripts still point at the old
flat folder layout, so they will not run without editing.

| Folder | What it was |
|---|---|
| `legacy_pixel_pipeline/` | First approach: raw 128×128 pixels → PCA (300 comps) → baseline models (LR, RF, GB, SVM), then LBP texture features + IGWO-tuned LightGBM. Replaced by CNN features. `baseline_results.csv` has the baseline scores. |
| `old_cnn_variants/` | Earlier CNN-feature ensembles (CatBoost variant), the first single-image predictor, a video script without a detector, an augmentation check, and a flat (non-hierarchical) species classifier. |
| `old_results/` | Model outputs of those experiments (`igwo_outputs`, `final_model_outputs`, `cnn_ml_model_output_hybrid`, `species_effb3_output`). |
