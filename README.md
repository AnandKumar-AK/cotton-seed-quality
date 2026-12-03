# Cotton Seed Quality Grading

Ordinal seed-cotton quality grading (5 classes, 1 = Best → 5 = Worst, driven mainly by fiber color and trash content) using a two-phase transfer-learning pipeline applied to two backbones:

| Notebook | Backbone | Role |
|---|---|---|
| **V13** | InceptionV3 | Baseline |
| **V14** | EfficientNetV2-S | Headline model |

Both notebooks use the identical training recipe (with backbone-specific adjustments listed below), the same dataset, the same source-level split and the same fixed seed, so their results are directly comparable. Together they produce the results reported in the accompanying manuscript (submitted to the *Journal of Cotton Research*).

## Results at a glance

Held-out test partition, n = 1,502 (identical for both models):

| Metric | InceptionV3 (V13) | EfficientNetV2-S (V14) |
|---|---|---|
| Test accuracy | 77.30% (1,161 / 1,502) | **84.62%** |
| Macro F1 | 0.772 | **0.844** |
| Within-one-grade accuracy | 96.1% | **98.4%** |
| Errors of ≥ 2 grades | 59 | **24** |
| Best ↔ Worst confusions | 0 | 0 |
| 5-fold CV accuracy (mean ± SD) | 74.30% ± 1.12% | **84.35% ± 1.57%** |
| CV fold range | 72.84–76.17% | 82.38–87.02% |

EfficientNetV2-S is **7.32 percentage points** higher than InceptionV3 on the identical test partition.

## Dataset

- Locally collected seed-cotton images, consensus-labeled into 5 ordinal grades.
- Class-imbalanced source set, balanced to ~2,000–2,006 images/class (10,012 total) via offline geometric augmentation (padding, cropping, horizontal/vertical flip, slight rotation and shifting). No color/intensity augmentation is used, to avoid altering grade-defining cues (whiteness, hue).
- **Partitioning is done at the source-image level, before augmentation** (70% train / 15% val / 15% test, stratified, fixed seed), so every augmented variant of a given source photo stays in the same partition as its original. This prevents near-duplicate leakage between splits.
- Held-out test partition: 1,502 images, shared by both notebooks.
- The dataset is not included in this repository; see the manuscript's "Availability of data and materials" section for the deposit location and DOI.

## Training recipe

Two-phase transfer learning on an ImageNet-pretrained backbone.

**Common to both models and both phases:**

- Cross-entropy loss with label smoothing 0.1
- Classifier head: `Input → Dropout(0.4) → Dense(512, ReLU, L2=1e-4) → Dropout(0.3) → Dense(5, softmax)`
- `BatchNormalization` deliberately **not** used in the head. An earlier head with BatchNorm after Dropout produced sharp, self-recovering validation-accuracy oscillations (the known variance-shift interaction between Dropout and BatchNorm); removing it resolved this.
- Early stopping on validation accuracy with best-weights restoration
- `ReduceLROnPlateau` (factor 0.5, patience 5 on validation loss)
- Phase 1 trains the head on cached, pre-extracted bottleneck features rather than re-running every image through the frozen backbone each epoch. This reduces Phase 1 from minutes/epoch to seconds/epoch (and, for InceptionV3, makes 5-fold cross-validation affordable).

**Model-specific settings:**

| Setting | InceptionV3 — Phase 1 | InceptionV3 — Phase 2 | EfficientNetV2-S — Phase 1 | EfficientNetV2-S — Phase 2 |
|---|---|---|---|---|
| Trainable layers | Classifier head only | Head + last ~30 of 312 backbone layers | Classifier head only | Head + block 6 and top conv/BN/activation layers (226 of 514 layers) |
| Input | Cached pooled features (2,048-d) | Raw images, 299 × 299 | Cached pooled features (1,280-d) | Raw images, 384 × 384 |
| Optimizer | Adam, lr 1e-3 | SGD (momentum 0.9), lr 1e-5, 3-epoch linear warm-up | Adam, lr 1e-3 | SGD (momentum 0.9), lr 1e-5, 3-epoch linear warm-up |
| Batch size | 64 | 32 | 64 | 16 |
| Epochs (best) | 30 | 65 (epochs 31–95; best at epoch 92) | 30 | 100 (epochs 31–130; best at epoch 129) |
| Early-stopping patience | 10 | 10 | 10 | 15 |
| Backbone BatchNorm | Frozen | Inference mode | Frozen | Inference mode |
| Precision | float32 | Mixed float16 where supported | float32 | Mixed float16 |

### Backbone-specific choices (EfficientNetV2-S vs. InceptionV3)

- **384 × 384 input** (vs. InceptionV3's native 299 × 299), closer to EfficientNetV2-S's recommended training resolution.
- **1,280-d pooled output** (vs. 2,048-d), so the classifier head's input dimension is adjusted accordingly.
- **`preprocess_input` is near-identity** for EfficientNetV2-S (normalization is baked into the model as a `Rescaling` layer), unlike InceptionV3's `[-1, 1]` scaling.
- **Unfreezing by layer-name prefix** (`block6`, `top_conv`, `top_bn`, `top_activation`) rather than a fixed layer count. EfficientNetV2-S's named-block structure doesn't map cleanly onto "last N layers" the way InceptionV3's does; this unfreezes 226 of 514 layers, a larger fraction that reflects finer layer granularity rather than a different design choice.
- **Batch size 16** (vs. 32), required to fit the larger 384 × 384 inputs in GPU memory.
- **Early-stopping patience 15** (vs. 10), because validation accuracy plateaued more slowly and noisily than for InceptionV3.

## Detailed results

### InceptionV3 (V13)

- Test accuracy 77.30%, macro F1 0.772, within-one-grade accuracy 96.1%, 59 errors of ≥ 2 grades, 0 Best ↔ Worst confusions.
- 5-fold cross-validation (fresh ImageNet-pretrained backbone per fold, same epoch budget): **74.30% ± 1.12%** (fold range 72.84–76.17%).
- Per class: the extreme grades (Best, Worst) are easiest; intermediate grades are hardest. The weakest class is **Better** (F1 0.638), confused mainly with Good (51/301) and Best (48/301).

### EfficientNetV2-S (V14)

- Test accuracy 84.62%, macro F1 0.844, within-one-grade accuracy 98.4%, 24 errors of ≥ 2 grades, 0 Best ↔ Worst confusions.
- 5-fold cross-validation (fresh ImageNet-pretrained backbone per fold, same epoch budget): **84.35% ± 1.57%** (folds: 82.38%, 87.02%, 84.82%, 83.32%, 84.22%). The held-out result (84.62%) lies within 0.3 points of the cross-validated mean, indicating it reflects genuine model performance rather than a favorable split.
- Per class: extreme grades remain easiest (Worst F1 0.949, Best F1 0.909). The weakest class is **Good** (F1 0.724, recall 0.663), mainly confused with Better (72/300). This is the same intermediate-grade difficulty pattern seen with InceptionV3, at a higher overall level.

## Notebook structure

The two notebooks are separate code files with the same overall flow.

### V13 — InceptionV3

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

### V14 — EfficientNetV2-S

1. Setup, imports, seeding, GPU/mixed-precision check
2. Mount Drive, rebuild the identical source-level split (same seed as the InceptionV3 notebook)
3. `tf.data` input pipeline at 384 × 384 (disk-cached)
4. Phase 1 bottleneck feature caching (1,280-d EfficientNetV2-S features)
5. Classifier head training (Phase 1)
6. Reassembly into an end-to-end image → prediction model
7. Phase 2 fine-tuning (unfreezing `block6` + top layers)
8. Training curves (Fig. 3 in the manuscript)
9. Final evaluation on the held-out test set (Table 5 and per-class results in the manuscript)
10. Model saving

## Environment

- Google Colab (GPU runtime), TensorFlow/Keras
- For V14, a T4 or better GPU is recommended: 384 × 384 inputs and batch size 16 are tuned for ~12–16 GB GPU memory. `EfficientNetV2S` is imported from `tensorflow.keras.applications.efficientnet_v2`.
- Data and checkpoints are read from / written to Google Drive
- `tf.keras.mixed_precision` is enabled automatically when a GPU is detected

## Reproducibility notes

- A fixed `SEED = 42` is used throughout (NumPy, Python `random`, TensorFlow, and the train/val/test split), identical in both notebooks, so re-running in a fresh session reproduces the same partition and the split is byte-for-byte the same across both models.
- File listings are `sorted()` before splitting so the split is deterministic across sessions and machines.
- Checkpoints and per-epoch logs are written to Google Drive after every epoch, so a session disconnect costs at most one epoch of progress. V13 also saves confusion-matrix figures there (`resultsV13__backup/`).
- V14 saves training/validation epoch logs as plain CSV (`log_phase1_head.csv`, `log_phase2_finetune.csv`) and uses them to regenerate Fig. 3 independently of the Colab session's in-memory history objects.

## Citation

If you use this code, please cite the associated manuscript (citation details to be added upon publication in the *Journal of Cotton Research*).
