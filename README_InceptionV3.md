# V13 — InceptionV3 Cotton Fiber Quality Classifier

Baseline model for ordinal seed-cotton quality grading (5 classes, 1 = Best → 5 = Worst, driven mainly by fiber color and trash content) using a two-phase InceptionV3 transfer-learning pipeline. This notebook produces the InceptionV3 results reported in the accompanying manuscript (submitted to the *Journal of Cotton Research*).

## Dataset

- Locally collected seed-cotton images, consensus-labeled into 5 ordinal grades.
- Class-imbalanced source set, balanced to ~2,000–2,006 images/class (10,012 total) via offline geometric augmentation (padding, cropping, horizontal/vertical flip, slight rotation and shifting) — no color/intensity augmentation, to avoid altering grade-defining cues (whiteness, hue).
- **Partitioning is done at the source-image level, before augmentation** (70% train / 15% val / 15% test, stratified, fixed seed), so every augmented variant of a given source photo stays in the same partition as its original. This prevents near-duplicate leakage between splits.
- Held-out test partition: 1,502 images, shared with the EfficientNetV2-S notebook for a direct, apples-to-apples comparison.
- Dataset is not included in this repository; see the manuscript's "Availability of data and materials" section for the deposit location and DOI.

## Model and training recipe

Two-phase transfer learning on an ImageNet-pretrained InceptionV3 backbone:

| Setting | Phase 1 (frozen backbone) | Phase 2 (fine-tuning) |
|---|---|---|
| Trainable layers | Classifier head only | Head + last ~30 of 312 backbone layers |
| Input | Cached pooled backbone features | Raw images, 299 × 299 |
| Optimizer | Adam, lr 1e-3 | SGD (momentum 0.9), lr 1e-5, 3-epoch linear warm-up |
| Batch size | 64 | 32 |
| Epochs (best) | 30 | 65 (epochs 31–95; best at epoch 92) |
| Early-stopping patience | 10 | 10 |
| Backbone BatchNorm | Frozen | Inference mode |
| Precision | float32 | Mixed float16 where supported |

Common to both phases: cross-entropy loss with label smoothing 0.1; classifier head `Input → Dropout(0.4) → Dense(512, ReLU, L2=1e-4) → Dropout(0.3) → Dense(5, softmax)`; `BatchNormalization` deliberately **not** used in the head (an earlier head with BatchNorm after Dropout produced sharp, self-recovering validation-accuracy oscillations — the known variance-shift interaction between Dropout and BatchNorm; removing it resolved this); early stopping on validation accuracy with best-weights restoration; `ReduceLROnPlateau` (factor 0.5, patience 5 on validation loss).

Phase 1 trains the head on cached, pre-extracted 2048-d bottleneck features rather than re-running every image through the frozen backbone each epoch, which reduces Phase 1 from minutes/epoch to seconds/epoch and makes 5-fold cross-validation affordable.

## Results (held-out test partition, n = 1,502)

| Metric | Value |
|---|---|
| Test accuracy | 77.30% (1,161 / 1,502) |
| Macro F1 | 0.772 |
| Within-one-grade accuracy | 96.1% |
| Errors of ≥ 2 grades | 59 |
| Best ↔ Worst confusions | 0 |

5-fold cross-validation (fresh ImageNet-pretrained backbone per fold, same epoch budget): **74.30% ± 1.12%** mean test accuracy (fold range 72.84–76.17%).

Per-class performance follows the same pattern reported for the EfficientNetV2-S model: the extreme grades (Best, Worst) are easiest; intermediate grades are hardest. The weakest class is **Better** (F1 0.638), confused mainly with Good (51/301) and Best (48/301).

## Notebook structure

1. Setup, imports, seeding, GPU/mixed-precision check
2. Mount Drive, unzip dataset
3. Build file list, source-level stratified train/val/test split
4. `tf.data` input pipeline (disk-cached, RGB-native decode)
5. Phase 1 bottleneck feature caching
6. Classifier head definition
7. Callbacks (early stopping, checkpointing, CSV logging, Drive backup)
8. Phase 1 training (head only)
9. Reassembly into an end-to-end image → prediction model
10. Phase 2 fine-tuning
11. Training curves (Fig. 2 in the manuscript)
12. Final evaluation on the held-out test set (Table 6/7 in the manuscript)
13. Model saving
14. 5-fold cross-validation
15. Evaluation on a held-out original (non-augmented) image reserve

## Environment

- Google Colab (GPU runtime), TensorFlow/Keras
- Data and checkpoints read from/written to Google Drive
- `tf.keras.mixed_precision` enabled automatically when a GPU is detected

## Reproducibility notes

- A fixed `SEED = 42` is used throughout (NumPy, Python `random`, TensorFlow, and the train/val/test split) so re-running in a fresh session reproduces the same partition.
- File listings are `sorted()` before splitting so the split is deterministic across sessions/machines.
- Checkpoints, per-epoch logs, and confusion-matrix figures are written to Google Drive (`resultsV13__backup/`) so a session disconnect costs at most one epoch of progress.

## Citation

If you use this code, please cite the associated manuscript (citation details to be added upon publication in the *Journal of Cotton Research*).
