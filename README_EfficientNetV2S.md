# V14 — EfficientNetV2-S Cotton Fiber Quality Classifier

Headline model for ordinal seed-cotton quality grading (5 classes, 1 = Best → 5 = Worst), applying the identical two-phase transfer-learning recipe used for the InceptionV3 baseline (see `README_InceptionV3.md`) to an EfficientNetV2-S backbone. This notebook produces the EfficientNetV2-S results reported in the accompanying manuscript (submitted to the *Journal of Cotton Research*) .

## Dataset

Same source dataset, source-level train/val/test partition, and fixed random seed as the InceptionV3 notebook, so results are directly comparable between the two backbones:

- 10,012 balanced images (~2,000–2,006/class) after offline geometric augmentation; partitioning performed at the source-image level **before** augmentation, so augmented variants of one photo never cross train/val/test boundaries.
- Held-out test partition: 1,502 images — the same partition evaluated in the InceptionV3 notebook.
- Dataset is not included in this repository; see the manuscript's "Availability of data and materials" section for the deposit location and DOI.

## Model and training recipe

Two-phase transfer learning on an ImageNet-pretrained EfficientNetV2-S backbone, using the same recipe as InceptionV3 with backbone-specific adjustments:

| Setting | Phase 1 (frozen backbone) | Phase 2 (fine-tuning) |
|---|---|---|
| Trainable layers | Classifier head only | Head + block 6 and top conv/BN/activation layers (226 of 514 layers) |
| Input | Cached pooled backbone features (1,280-d) | Raw images, 384 × 384 |
| Optimizer | Adam, lr 1e-3 | SGD (momentum 0.9), lr 1e-5, 3-epoch linear warm-up |
| Batch size | 64 | 16 |
| Epochs (best) | 30 | 100 (epochs 31–130; best at epoch 129) |
| Early-stopping patience | 10 | 15 |
| Backbone BatchNorm | Frozen | Inference mode |
| Precision | float32 | Mixed float16 |

Common to both phases: cross-entropy loss with label smoothing 0.1; classifier head `Input → Dropout(0.4) → Dense(512, ReLU, L2=1e-4) → Dropout(0.3) → Dense(5, softmax)`, identical to the InceptionV3 head; early stopping on validation accuracy with best-weights restoration; `ReduceLROnPlateau` (factor 0.5, patience 5 on validation loss).

**Backbone-specific choices and why:**
- **384 × 384 input** (vs. InceptionV3's native 299 × 299) — closer to EfficientNetV2-S's recommended training resolution.
- **1,280-d pooled output** (vs. InceptionV3's 2,048-d) — the classifier head's input dimension is adjusted accordingly.
- **`preprocess_input` is near-identity** for EfficientNetV2-S (normalization is baked into the model as a `Rescaling` layer), unlike InceptionV3's `[-1, 1]` scaling.
- **Unfreezing by layer-name prefix** (`block6`, `top_conv`, `top_bn`, `top_activation`) rather than a fixed layer count — EfficientNetV2-S's named-block structure doesn't map cleanly onto "last N layers" the way InceptionV3's does; this unfreezes 226 of 514 layers, a larger fraction that reflects finer layer granularity rather than a different design choice.
- **Batch size 16** (vs. 32) — required to fit the larger 384×384 inputs in GPU memory.
- **Early-stopping patience 15** (vs. 10) — validation accuracy plateaued more slowly and noisily than InceptionV3's.

## Results (held-out test partition, n = 1,502)

| Metric | Value |
|---|---|
| Test accuracy | **84.62%** |
| Macro F1 | 0.844 |
| Within-one-grade accuracy | 98.4% |
| Errors of ≥ 2 grades | 24 |
| Best ↔ Worst confusions | 0 |

This is **7.32 percentage points higher** than InceptionV3 on the identical test partition.

5-fold cross-validation (fresh ImageNet-pretrained backbone per fold, same epoch budget): **84.35% ± 1.57%** mean test accuracy (folds: 82.38%, 87.02%, 84.82%, 83.32%, 84.22%). The held-out result (84.62%) lies within 0.3 points of the cross-validated mean, indicating it reflects genuine model performance rather than a favorable split.

Per-class: extreme grades remain easiest (Worst F1 0.949, Best F1 0.909); the weakest class is **Good** (F1 0.724, recall 0.663), mainly confused with Better (72/300) — the same intermediate-grade difficulty pattern seen with InceptionV3, at a higher overall level.

## Notebook structure

1. Setup, imports, seeding, GPU/mixed-precision check
2. Mount Drive, rebuild the identical source-level split (same seed as InceptionV3 notebook)
3. `tf.data` input pipeline at 384×384 (disk-cached)
4. Phase 1 bottleneck feature caching (1,280-d EfficientNetV2-S features)
5. Classifier head training (Phase 1)
6. Reassembly into an end-to-end image → prediction model
7. Phase 2 fine-tuning (unfreezing `block6` + top layers)
8. Training curves (Fig. 3 in the manuscript)
9. Final evaluation on the held-out test set (Table 5 and per-class results in the manuscript)
10. Model saving

## Environment

- Google Colab (GPU runtime, T4 or better recommended — 384×384 inputs and batch size 16 are tuned for ~12–16 GB GPU memory)
- TensorFlow/Keras; `EfficientNetV2S` from `tensorflow.keras.applications.efficientnet_v2`
- Data and checkpoints read from/written to Google Drive
- `tf.keras.mixed_precision` enabled automatically when a GPU is detected

## Reproducibility notes

- A fixed `SEED = 42` is used throughout, identical to the InceptionV3 notebook, so the train/val/test split is byte-for-byte the same across both notebooks.
- File listings are `sorted()` before splitting for deterministic re-splitting across sessions.
- Checkpoints and per-epoch CSV logs are synced to Google Drive after every epoch so a runtime disconnect costs at most one epoch of progress.
- Training/validation epoch logs are saved as plain CSV (`log_phase1_head.csv`, `log_phase2_finetune.csv`) and used to regenerate Fig. 3 independently of the Colab session's in-memory history objects.

## Citation

If you use this code, please cite the associated manuscript (citation details to be added upon publication in the *Journal of Cotton Research*).
