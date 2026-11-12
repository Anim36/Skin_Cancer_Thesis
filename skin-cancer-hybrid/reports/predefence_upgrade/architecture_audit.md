# Architecture Audit — Pre-Defence Upgrade

**Scope:** read-only audit of `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
against the ten-component target architecture.
**Date of audit:** state machine reached from the repository as it stands now.
**Method:** source reading plus in-memory forward/backward probes on the real
GPU. No file was modified, no training was started, no checkpoint was written.

---

## 0. Verification environment

| Property | Value |
|---|---|
| Python | 3.12.4 (`.venv`) |
| PyTorch | 2.4.1+cu118 |
| torchvision | 0.19.1+cu118 |
| timm | 1.0.9 |
| OpenCV | 4.10.0 |
| GPU | NVIDIA GeForce GTX 1070, 8.00 GiB, CC 6.1, 15 SMs |
| System RAM | 15.88 GiB total, 8 logical cores |

This matches the stated target hardware. The environment is already correct;
no package installation or upgrade is required.

---

## 1. Repository inventory

### 1.1 Top-level layout

```
skin-cancer-hybrid/
├── configs/          default, dataset, model, training, evaluation (+ local.yaml)
├── data/             loaders/, preprocessing, augmentation, metadata, pipeline,
│                     segmentation_dataset, label_mapping, deduplication,
│                     duplicate_detection, splitting, harmonization
├── models/           attention, classifier, efficientnetv2, fusion,
│                     hybrid_model, losses, metadata_encoder, unet
├── training/         train_baseline, train_hybrid, train_unet, trainer,
│                     ablation_study, hyperparameter_search, cli_utils
├── evaluation/       evaluate.py
├── explainability/   gradcam, visualization, segmentation_viz
├── inference/        predict, predict_batch
├── tests/            16 test modules, 312 test functions
├── scripts/          40+ preparation / audit / analysis scripts
├── utils/            config, hardware, logging_utils, seeding
├── reports/          audited manifests, audit evidence, run reports
├── runs/             7 run directories with checkpoints
└── data/raw/         ham10000, isic2018, isic2019, pad_ufes20 (28.14 GiB)
```

### 1.2 Component map

| Component | File | Key classes / functions |
|---|---|---|
| Backbone | `models/efficientnetv2.py` | `EfficientNetV2Backbone`, `BackboneConfig`, `PretrainedWeightsError` |
| Attention | `models/attention.py` | `ChannelAttention`, `SpatialAttention`, `CBAM`, `build_attention` |
| Fusion | `models/fusion.py` | `FusionLayer` (`concat`/`gated`/`attention`/`concat_gated`), `build_fusion` |
| Metadata encoder | `models/metadata_encoder.py` | `MetadataEncoderNetwork`, `MetadataNetworkConfig` |
| Metadata preprocessing | `data/metadata.py` | `MetadataEncoder`, `MetadataConfig`, `encode_metadata_row` |
| Classifier | `models/classifier.py` | `ClassificationHead`, `ClassifierConfig` |
| Losses | `models/losses.py` | `WeightedFocalLoss`, `WeightedCrossEntropyLoss`, `compute_class_weights` |
| Segmentation | `models/unet.py` | `UNet`, `UNetConfig`, `AttentionGate`, `DoubleConv` |
| Composite model | `models/hybrid_model.py` | `HybridSkinCancerModel`, `HybridModelConfig`, `build_hybrid_model`, `build_model_from_checkpoint_payload` |
| Preprocessing | `data/preprocessing.py` | `PreprocessingPipeline`, `remove_hair_dullrazor`, `apply_clahe`, `denoise_image`, `normalize_image` |
| Augmentation | `data/augmentation.py` | `AugmentationConfig`, `build_train_augmentations` |
| Grad-CAM | `explainability/gradcam.py` | `GradCAM`, `GradCAMResult`, `resolve_target_layer`, `overlay_heatmap` |
| Segmentation trainer | `training/train_unet.py` | `DiceBCELoss`, `build_segmentation_loss` |

### 1.3 Existing checkpoints (must not be modified)

| Run | Checkpoints | Notes |
|---|---|---|
| `runs/hybrid_20261109-181003/` | `best.pth`, `last.pth` (225.38 MB each) | **current V3**; `data_summary.json` records `metadata_dim: 0` |
| `runs/hybrid_full_20261108/` | `best.pth`, `last.pth` | V1 hybrid |
| `runs/hybrid_v2_weighted_ce_20261108/` | `best.pth`, `last.pth` | V2, weighted CE |
| `runs/hybrid_smoke_20261108/` | `best.pth`, `last.pth` | smoke test |
| `runs/baseline_smoke_20261107/` | `best.pth`, `last.pth` (222.25 MB) | baseline |
| `runs/_aborted_randominit_baseline_2026-11-06/` | `best.pth`, `last.pth` | aborted random-init control |

No `checkpoints/` directory exists at the project root; all artefacts live under
`runs/`. Nothing in `runs/` is tracked by git.

### 1.4 Test coverage

16 modules, 312 test functions:

| Module | Tests | Module | Tests |
|---|---|---|---|
| `test_models.py` | 37 | `test_audited_manifest.py` | 28 |
| `test_end_to_end.py` | 29 | `test_training_evaluation.py` | 24 |
| `test_datasets.py` | 22 | `test_segmentation_and_splitting.py` | 22 |
| `test_preprocessing.py` | 20 | `test_metadata.py` | 16 |
| `test_pre_training_safety.py` | 14 | `test_pretrained_weights.py` | 14 |
| `test_readiness_regressions.py` | 13 | `test_run_isolation.py` | 13 |
| `test_duplicate_criterion.py` | 12 | `test_resume_reproducibility.py` | 10 |
| `test_losses.py` | 22 | `test_end_to_end_pipeline.py` | 6 |

---

## 2. Ten-component audit

### Component 1 — Image Acquisition

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source files | `data/loaders/{base,ham10000,isic2018,isic2019,pad_ufes20}.py`, `data/pipeline.py`, `data/datasets.py` |
| Key names | `BaseDatasetLoader`, `SampleRecord`, `DatasetManifest`, `SkinCancerDataset`, `prepare_data_from_audited_manifest` |
| Enabled in primary config | Yes — `datasets.enabled` has all four datasets true |
| Tested | Yes — `test_datasets.py` (22), `test_audited_manifest.py` (28) |

The audited manifest carries `image_path`, `dataset`, `image_id`, `native_label`,
`canonical_label`, `split_group_id`, `sha256`, `split`. Every referenced image
file exists: a deterministic sample of 574 rows (every 37th) resolved 574/574
on disk.

**Gap:** the manifest has **no `metadata` column**, so the clinical-metadata
half of acquisition cannot be sourced from the manifest as it stands (see
Component 5 and `dataset_feasibility.md`).

---

### Component 2 — Image Enhancement

**Status: IMPLEMENTED AND VERIFIED** (denoising shipped but off by default)

| Aspect | Detail |
|---|---|
| Source file | `data/preprocessing.py` |
| Key names | `PreprocessingPipeline`, `PreprocessConfig`, `remove_hair_dullrazor`, `remove_hair_morphological`, `apply_clahe`, `denoise_image`, `normalize_image`, `preprocess_mask` |
| Config | `configs/dataset.yaml` → `preprocessing.*` |
| Enabled in primary config | hair_removal **true** (dullrazor), clahe **true**, denoise **false**, normalize **imagenet** |
| Tested | Yes — `test_preprocessing.py` (20 tests) |

All five required operations exist. Denoising (`cv2.fastNlMeansDenoisingColored`)
is implemented and wired to `preprocessing.denoise`, but the flag is `false` in
`configs/dataset.yaml`. CLAHE is applied to the LAB luminance channel only, so
chroma — a diagnostic cue in dermoscopy — is preserved. Hair removal runs at
original resolution before resizing, which is the correct order.

**Gap:** denoising is off. Enabling it is a one-line config change, but it must
be justified by an ablation, not switched on silently.

---

### Component 3 — Lesion Segmentation

**Status: PARTIALLY IMPLEMENTED — architecture complete, ground truth BLOCKED BY DATA AVAILABILITY for the audited split**

| Aspect | Detail |
|---|---|
| Source files | `models/unet.py`, `data/segmentation_dataset.py`, `data/datasets.py` (`SegmentationDataset`), `training/train_unet.py` |
| Key names | `UNet`, `UNetConfig`, `AttentionGate`, `build_segmentation_pairs`, `validate_mask_pair`, `split_segmentation_pairs` |
| Enabled in primary config | **No** — `hybrid.use_segmentation: false`, `hybrid.unet_checkpoint: null` |
| Tested | Yes — `test_segmentation_and_splitting.py` (22 tests) |

The U-Net (4-level encoder/decoder, attention-gated skips, GroupNorm, optional
deep supervision, 8.72 M parameters) is complete and tested, and the hybrid
model already gates it correctly: `HybridSkinCancerModel._build_segmenter`
raises `RuntimeError` when `use_segmentation=True` without a trained
checkpoint, so a random segmentor can never silently degrade the pipeline.

**The data problem.** Ground-truth masks exist on disk —
`data/raw/isic2018/ISIC2018_Task1_Training_GroundTruth/` holds 2,594 PNG masks
with matching inputs in `ISIC2018_Task1-2_Training_Input/`. But:

- the audited manifest contains **zero ISIC2018 rows** (it is HAM10000 10,012 +
  ISIC2019 11,207);
- of the 2,594 mask image ids, **1** appears in the manifest;
- **no** HAM10000 or ISIC2019 ground-truth masks exist anywhere on disk.

So the U-Net can be **trained** on ISIC2018 Task 1 (2,594 image/mask pairs) and
then applied to HAM10000/ISIC2019 at inference as a general-purpose lesion
segmenter. What cannot be done is *supervised segmentation evaluation on the
audited data itself* — there is no ground truth for the audited images.

This must be reported honestly in the thesis: segmentation performance can be
reported on ISIC2018 Task 1, and the segmentation's effect on classification can
be reported as an ablation on the audited split, but no claim of "validated
segmentation accuracy on the training data" is possible.

---

### Component 4 — EfficientNetV2 Feature Extraction

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source file | `models/efficientnetv2.py` |
| Key names | `EfficientNetV2Backbone`, `BackboneConfig`, `forward_features`, `get_last_conv_module`, `parameter_groups` |
| Config | `configs/model.yaml` → `backbone.*`: `name: tf_efficientnetv2_s`, `pretrained: true` |
| Enabled in primary config | Yes |
| Tested | Yes — `test_pretrained_weights.py` (14), `test_models.py` (37) |

`feature_dim = 1280`. The backbone raises `PretrainedWeightsError` rather than
degrading to random initialisation when the ImageNet weights cannot be loaded
— a scientifically important guard that must be preserved.

`forward_features` returns the pooled `(N, 1280)` vector. The 4-D spatial map is
obtained separately via `self.model.forward_features(images)`, which is what the
attention path uses.

**Gap:** none. This component is suitable as-is.

---

### Component 5 — Clinical Metadata Encoder

**Status: PARTIALLY IMPLEMENTED — code complete and tested, data pipeline BLOCKED BY DATA AVAILABILITY**

| Aspect | Detail |
|---|---|
| Source files | `data/metadata.py` (fitting/transform), `models/metadata_encoder.py` (network) |
| Key names | `MetadataEncoder`, `MetadataConfig`, `MetadataEncoderNetwork`, `MetadataNetworkConfig`, `encode_metadata_row` |
| Config | `configs/model.yaml` → `metadata_encoder.*`; `configs/dataset.yaml` → `metadata.*` |
| Enabled in primary config | **No** — `metadata.source_datasets: ["pad_ufes20"]`, and the V3 run recorded `metadata_dim: 0` |
| Tested | Yes — `test_metadata.py` (16 tests) |

Both halves exist and are well designed:

- `MetadataEncoder.fit()` fits medians/means/stds and category vocabularies on
  the **training split only**, refuses to fit if a target-like column is
  present (`FORBIDDEN_FEATURE_NAMES`), and reserves `<MISSING>`/`<UNKNOWN>`
  tokens so an absent site is never conflated with a real category.
- `MetadataEncoderNetwork` learns a dedicated **missing-metadata embedding**
  and adds it for samples without clinical data — the model learns what "no
  clinical information" means rather than receiving an imputed fake age.

**Why it is currently disabled — two independent causes:**

1. `prepare_data_from_audited_manifest` hardcodes `adapted["has_metadata"] = False`
   and `adapted["metadata"] = "{}"` (`data/pipeline.py` lines 716–717) and
   returns `metadata_encoder=None`. The audited manifest has no metadata column.
2. `configs/dataset.yaml` restricts `metadata.source_datasets` to
   `["pad_ufes20"]`, and PAD-UFES-20 is **not in the audited manifest**.

The raw metadata *is* available for the audited rows — see
`dataset_feasibility.md`: HAM10000 and ISIC2019 both ship age, sex and
localization with ≥98 % coverage. The blocker is entirely in the plumbing:
the loader never populates metadata for the audited path, and the dataset
config excludes the two datasets that actually have it.

---

### Component 6 — Feature Fusion Layer

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source file | `models/fusion.py` |
| Key names | `FusionLayer`, `build_fusion` |
| Config | `configs/model.yaml` → `fusion.type: concat`, `fusion.fusion_dim: 256` |
| Enabled in primary config | Yes (in the image-only mode, metadata_dim = 0) |
| Tested | Yes — `test_models.py` |

Four strategies are implemented (`concat`, `gated`, `attention`, `concat_gated`),
all projecting into a common `fusion_dim` so the classifier is identical
regardless of the strategy. The metadata-free path projects the image features
straight to `fusion_dim`, which is what runs today.

Missing-metadata safety is handled at two levels: `FusionLayer` accepts
`metadata_features=None` and falls back to the image-only projection, and
`MetadataEncoderNetwork` adds the learned missing embedding per sample.

**Minor gap:** `configs/model.yaml` declares
`fusion.missing_metadata_fallback: "learned_token"`, but no code reads that
key — the actual fallback is the `MetadataEncoderNetwork.missing_embedding`.
The config key is decorative; it should either be wired up or removed.

---

### Component 7 — Attention Module

**Status: PARTIALLY IMPLEMENTED — implemented, tested, enabled, but at the WRONG POSITION for the target architecture**

| Aspect | Detail |
|---|---|
| Source file | `models/attention.py` |
| Key names | `ChannelAttention`, `SpatialAttention`, `CBAM`, `build_attention` |
| Config | `configs/model.yaml` → `attention.enabled: true`, `type: cbam`, `apply_on: features` |
| Enabled in primary config | Yes — but **before** fusion, not after |
| Tested | Yes — `test_models.py` covers shapes, weights, the factory, and even-kernel rejection |

`ChannelAttention` is squeeze-and-excitation; `SpatialAttention` is the 7×7
channel-avg/max convolution; `CBAM` chains channel-then-spatial.

**The positional problem — the central architectural finding.** The target
architecture requires:

```
Image Features + Metadata Features → Feature Fusion → Attention → Dense Classifier
```

The implementation does this instead:

```
Backbone → CBAM (on the 4-D map) → global average pool → Fusion → Dense Classifier
```

`HybridSkinCancerModel.extract_image_features` applies attention to the
`(N, 1280, 7, 7)` map *before* pooling and fusion. `HybridModelConfig.attention_apply_on`
only accepts `"features"`, and `extract_image_features` raises `ValueError` for
anything else.

**Empirical proof that the existing CBAM cannot be moved to the post-fusion
position unchanged.** Running the real modules on a `(N, 256)` fused vector:

```
CBAM(256) on (2, 256)              -> RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: [1, 1]
ChannelAttention(256) on (2, 256)  -> RuntimeError: ... but got input of size: [1, 1]
SpatialAttention(7) on (2, 256)    -> RuntimeError: ... but got input of size: [2, 2]
```

The current modules are **4-D only**. Three candidate adaptations were tested:

| Adaptation | Result | Verdict |
|---|---|---|
| `(N, D)` → `(N, D, 1, 1)` → CBAM → pool back | Runs; gradients flow | **Rejected** — with H=W=1 the spatial map has exactly one position (`spatial weight map shape: (2, 1, 1, 1)`), so the "spatial attention" degenerates to a scalar. Not a spatial attention in any meaningful sense. |
| `(N, D)` → Linear → `(N, C, H, W)` grid → CBAM | Runs; gradient reaches the fused vector | **Viable** — a learned projection of the fused vector into a small spatial grid, then genuine 2-D CBAM. Costs parameters and needs justification. |
| Channel-only attention on `(N, D, 1, 1)` | Runs; gradients flow | **Viable** — preserves channel-attention semantics exactly, drops spatial attention. |

The honest engineering position: **spatial attention cannot operate on a 1-D
fused vector.** Either the fused representation must be given a spatial
structure (projected grid), or the post-fusion attention must be
channel-only, or attention must stay before fusion (which is what the
current architecture does and which is well founded). This is a genuine
scientific design decision for the pre-defence, not an implementation detail.

---

### Component 8 — Dense Classification Layer

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source file | `models/classifier.py` |
| Key names | `ClassificationHead`, `ClassifierConfig`, `build_classifier_head` |
| Config | `configs/model.yaml` → `classifier.head_dims: [256, 128]`, `dropout: 0.3`, `batch_norm: true`, `activation: gelu` |
| Enabled in primary config | Yes |
| Tested | Yes — `test_models.py`, `test_losses.py` |

Fully connected layers with BatchNorm1d, GELU and dropout. BatchNorm1d is
safely switched to eval mode for a batch of one, which matters for
single-image inference.

**Gap:** none.

---

### Component 9 — Softmax Output

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source files | `models/classifier.py` (logits), `models/hybrid_model.py` (`predict_proba`), `models/losses.py` |
| Key names | `ClassificationHead.output`, `HybridSkinCancerModel.predict_proba`, `WeightedFocalLoss` |
| Enabled in primary config | Yes |
| Tested | Yes — `test_end_to_end.py` asserts `sum(probabilities) == 1.0` |

The model returns **logits** during training (numerically stable for
cross-entropy) and applies the softmax explicitly in `predict_proba`. The
canonical class order is `MEL, NV, BCC, AKIEC, BKL, DF, VASC`, confirmed by
`data/label_mapping.py::UNIFIED_CLASSES` and by the V3 run's
`data_summary.json`.

The weighted focal loss (`gamma = 2.0`, `effective_number` weights capped at
ratio 10, normalised) is implemented and computes class weights from the
**training split only**.

**Gap:** none.

---

### Component 10 — Grad-CAM Explainability

**Status: IMPLEMENTED AND VERIFIED**

| Aspect | Detail |
|---|---|
| Source files | `explainability/gradcam.py`, `explainability/visualization.py`, `explainability/segmentation_viz.py` |
| Key names | `GradCAM`, `GradCAMResult`, `resolve_target_layer`, `overlay_heatmap` |
| Config | `configs/model.yaml` → `gradcam.*` |
| Enabled in primary config | Yes — `HybridSkinCancerModel.gradcam_target_layer()` returns the attention module |
| Tested | Yes — `test_end_to_end.py` (`test_gradcam_explanation_is_produced`), `test_end_to_end_pipeline.py` (`test_gradcam_runs_against_the_real_model`) |

The implementation is written directly against PyTorch and correctly handles
the `torch.no_grad()` context (`SkinCancerPredictor.predict` is decorated with
`@torch.no_grad()` and calls `explain`), re-enabling grad explicitly.

Heatmaps are class-specific, normalised to [0, 1], upsampled to the input
resolution, and overlaid with `overlay_heatmap`. `GradCAMResult.save()` writes
both the heatmap and the overlay PNG.

**Gap:** the "correct and incorrect prediction examples" requirement needs an
explicit reporting script that selects cases by prediction correctness; the
mechanism exists but the reporting step does not.

**Interaction risk with the architecture change.** If attention moves after
fusion, `gradcam_target_layer()` must change: a 1-D attention output has no
spatial dimension, so Grad-CAM would produce a uniform map. The current code
already documents this (`_compute_heatmaps` handles a 2-D activation by
summing channels and warns that "the caller should then choose a convolutional
target layer instead"). The target layer must remain a 4-D convolutional
module — the backbone's last conv — if attention moves after fusion.

---

## 3. Summary table

| # | Component | Status | Enabled now | Blocking gap |
|---|---|---|---|---|
| 1 | Image acquisition | IMPLEMENTED AND VERIFIED | Yes | no metadata column in manifest |
| 2 | Image enhancement | IMPLEMENTED AND VERIFIED | Yes | denoising off by default |
| 3 | Lesion segmentation | PARTIALLY IMPLEMENTED | No | no U-Net checkpoint; no GT masks for audited rows |
| 4 | EfficientNetV2 features | IMPLEMENTED AND VERIFIED | Yes | — |
| 5 | Clinical metadata encoder | PARTIALLY IMPLEMENTED | No | audited path hardcodes no metadata; config excludes HAM10000/ISIC2019 |
| 6 | Feature fusion | IMPLEMENTED AND VERIFIED | Yes | dead config key |
| 7 | Attention | PARTIALLY IMPLEMENTED | Yes (before fusion) | 4-D only; cannot move after fusion unchanged |
| 8 | Dense classification | IMPLEMENTED AND VERIFIED | Yes | — |
| 9 | Softmax output | IMPLEMENTED AND VERIFIED | Yes | — |
| 10 | Grad-CAM | IMPLEMENTED AND VERIFIED | Yes | needs correct/incorrect example reporter |

---

## 4. Component-to-file index

| Component | Primary file(s) |
|---|---|
| 1 Image acquisition | `data/loaders/*.py`, `data/pipeline.py`, `data/datasets.py` |
| 2 Image enhancement | `data/preprocessing.py`, `data/augmentation.py` |
| 3 Lesion segmentation | `models/unet.py`, `data/segmentation_dataset.py`, `training/train_unet.py` |
| 4 EfficientNetV2 | `models/efficientnetv2.py` |
| 5 Metadata encoder | `data/metadata.py`, `models/metadata_encoder.py` |
| 6 Fusion | `models/fusion.py` |
| 7 Attention | `models/attention.py` |
| 8 Dense classifier | `models/classifier.py` |
| 9 Softmax | `models/hybrid_model.py` (`predict_proba`), `models/losses.py` |
| 10 Grad-CAM | `explainability/gradcam.py` |
