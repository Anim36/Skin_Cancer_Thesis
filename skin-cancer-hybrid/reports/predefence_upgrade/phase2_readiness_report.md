# Phase 2 Readiness Report — Pre-Defence Thesis Architecture

**Project:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Thesis:** *An Explainable Hybrid Deep Learning Framework for Early Skin Cancer Detection*
**Report date:** 2026-11-10
**Scope:** preparation and non-training verification only

---

> ## Statement on training
>
> **No training was started.** No U-Net training, no classifier training or
> fine-tuning, no optimiser step, no backward pass, no evaluation or tuning
> on the reserved holdout. Every measurement in this report comes from
> `torch.inference_mode()` / `torch.no_grad()` forward passes, from static
> inspection, or from the test suite. The project now waits for an explicit,
> separate training approval.

---

## 1. Executive summary

| Area | Status | Evidence |
| --- | --- | --- |
| Audited manifest integrity | **Preserved** | SHA-256 re-verified after all work: `7d49ab5f…23c91a2` |
| All 12 checkpoints preserved | **Preserved** | 12 `.pth` files, none modified, all SHA-256 recorded |
| EfficientNetV2-L mandatory | **Enforced** | `from_config({})` → `tf_efficientnetv2_l.in1k`; 117,234,272 backbone params |
| `segmentation_blend="mean"` defect | **Fixed** | was algebraically the identity; now lesion-mean fill |
| Fusion compatibility (B4) | **Verified** | all 4 modes: direct path ≡ split path (`allclose`, atol 1e-5) |
| ISIC 2018 Task 1 audit | **Complete** | 2594/2594 pairs, 0 shape mismatches, 0 duplicates, 0 empty masks |
| Leakage-free segmentation split | **Created** | 2205 train / 389 val over 2589 perceptual-hash groups |
| Internal holdout contamination | **None** | 0 of 2254 holdout images appear in the segmenter's data |
| U-Net training pipeline | **Prepared, not run** | CLI, loss, scheduler, early stop, resume, logging all present |
| Hybrid inference chain | **Verified** | 8/8 checks pass; metadata-present and metadata-absent both run |
| Trained U-Net checkpoint | **MISSING** | 0 candidates — segmentation path **cannot be quality-validated** |
| GTX 1070 readiness | **Measured (inference)** | FP32 confirmed faster than AMP at bs 1/2/4 |
| Test suite | **534 passed** | 496 baseline + 27 new (segmentation pipeline) + 11 new (split) |

### The two things that matter most

1. **The segmentation-enabled path cannot be quality-validated yet.** No trained
   U-Net checkpoint exists anywhere in the repository. The chain is structurally
   verified, but a randomly initialised segmentor produces meaningless masks.
   This is reported as a blocker, not papered over.
2. **The `mean` blend was a no-op.** `images * mask + images * (1 - mask)`
   simplifies to `images`, so the mode was indistinguishable from `none` while
   still appearing in the configuration. It is now a distinct lesion-mean fill,
   with a regression test that asserts all four modes are pairwise distinct.

---

## 2. Phase 1 — Checkpoint and architecture integrity

### 2.1 Baseline recorded

| Property | Value |
| --- | --- |
| Git branch | `main` |
| Git HEAD | `42a92fb3f5dc7b4e98777dfcb63a8a5dd61c5f92` |
| Audited manifest SHA-256 | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` |
| Manifest SHA-256 matches expected | **yes** (re-verified *after* all changes) |
| Manifest size | 5,079,349 bytes |
| Checkpoints present | **12** (all preserved, none modified) |

No `git reset`, `git clean`, `--force`, commit, stage, stash, checkout or push
was executed at any point. No file outside the repository was deleted.

### 2.2 Checkpoint audit — every checkpoint is legacy EfficientNetV2-S

All 12 checkpoints were opened and their stored configuration read. **All 12
are `tf_efficientnetv2_s`** — legacy V1/V2/V3 artefacts, not EfficientNetV2-L.

| Run | Checkpoint | Backbone | Params | Epoch (best/last) |
| --- | --- | --- | ---: | --- |
| `_aborted_randominit_baseline_2026-11-06` | `best.pth` | `tf_efficientnetv2_s` | 20,694,743 | 0 / 0 |
| `_aborted_randominit_baseline_2026-11-06` | `last.pth` | `tf_efficientnetv2_s` | 20,694,743 | 0 / 0 |
| `baseline_smoke_20261107` | `best.pth` | `tf_efficientnetv2_s` | 20,694,743 | 0 / 0 |
| `baseline_smoke_20261107` | `last.pth` | `tf_efficientnetv2_s` | 20,694,743 | 0 / 0 |
| `hybrid_full_20261108` | `best.pth` | `tf_efficientnetv2_s` | 20,966,793 | 18 / 28 |
| `hybrid_full_20261108` | `last.pth` | `tf_efficientnetv2_s` | 20,966,793 | 18 / 28 |
| `hybrid_smoke_20261108` | `best.pth` | `tf_efficientnetv2_s` | 20,966,793 | 0 / 0 |
| `hybrid_smoke_20261108` | `last.pth` | `tf_efficientnetv2_s` | 20,966,793 | 0 / 0 |
| `hybrid_v2_weighted_ce_20261108` | `best.pth` | `tf_efficientnetv2_s` | 20,966,793 | 38 / 48 |
| `hybrid_v2_weighted_ce_20261108` | `last.pth` | `tf_efficientnetv2_s` | 20,966,793 | 38 / 48 |
| `hybrid_20261109-181003` | `best.pth` | `tf_efficientnetv2_s` | 20,966,793 | 21 / 31 |
| `hybrid_20261109-181003` | `last.pth` | `tf_efficientnetv2_s` | 20,966,793 | 21 / 31 |

**Separation.** The parameter counts separate the two families unambiguously:
the legacy family is ~20.7–21.0 M parameters, the mandated EfficientNetV2-L
backbone is **117,234,272** parameters (117.9 M for the complete hybrid
model). A legacy checkpoint therefore *cannot* load into the L architecture:
the tensor shapes differ and `load_state_dict` is strict.

**Which weights are pretrained, which are trained project checkpoints.**

| Weights | Origin | Status |
| --- | --- | --- |
| EfficientNetV2-L backbone | ImageNet (`tf_efficientnetv2_l.in1k`) | **Pretrained**, loaded via `timm`; a `PretrainedWeightsError` is raised rather than silently degrading to a random initialisation |
| U-Net segmentor (8,721,205 params) | — | **Untrained** — no checkpoint exists |
| Classifier head, fusion, metadata encoder, attention | — | **Untrained** for the L architecture — all 12 checkpoints are S-based |
| The 12 legacy checkpoints | project training runs (S backbone) | Preserved, loadable into their own S architecture |

### 2.3 EfficientNetV2-L is mandatory — verified, not assumed

| Check | Result |
| --- | --- |
| `DEFAULT_BACKBONE_NAME` | `tf_efficientnetv2_l.in1k` |
| `REQUIRED_VARIANT_TOKEN` | `l` |
| `BackboneConfig().name` | `tf_efficientnetv2_l.in1k` |
| `BackboneConfig.from_config({}).name` | `tf_efficientnetv2_l.in1k` |
| `HybridModelConfig.from_config({}).backbone_name` | `tf_efficientnetv2_l.in1k` |
| `HybridModelConfig().backbone_name` | `tf_efficientnetv2_l.in1k` |
| Real backbone `model_name` | `tf_efficientnetv2_l.in1k` |
| `feature_dim` | 1280 (equals `model.num_features`, read from the model) |
| Backbone parameters | 117,234,272 |
| Output shape | `(1, 1280)` |

The `_resolve_model_name` step is strict about the size variant: an `-l`
request may only resolve to an `-l` checkpoint, and a name with *no* size
token resolves only within `-l`. The only permitted substitution is the
implementation port (`efficientnetv2_l` → `tf_efficientnetv2_l`), because
the original PyTorch port ships no ImageNet weights in `timm`. A
construction-time guard rejects any resolved model whose variant differs
from the requested one.

**V1/V2/V3 compatibility is preserved:** an explicitly configured
`tf_efficientnetv2_s` name is honoured as-is, which is what keeps the 12
legacy checkpoints loadable into their own S architecture.

---

## 3. Phase 2 — Confirmed code issues

### 3.1 I5 — `segmentation_blend="mean"` was a no-op (**fixed**)

**Before:**

```python
if blend == "mean":
    # Only the mask is applied; the background keeps the image.
    return images * mask + images * (1.0 - mask)
```

That expression simplifies to `images` for every pixel, so `mean` was
algebraically identical to `none` — the mode had no effect at all while still
appearing in the configuration. The prior GPU report had already flagged this
as *"algebraically the identity"*.

**After:** the lesion region is preserved and the background is replaced by the
mean colour of the **lesion region itself** (per channel):

```python
mask_area = mask.sum(dim=(2, 3), keepdim=True)
lesion_mean = (images * mask).sum(dim=(2, 3), keepdim=True) / (mask_area + 1e-6)
lesion_mean = torch.where(mask_area > 0, lesion_mean, per_image_mean)
return images * mask + lesion_mean * (1.0 - mask)
```

An empty mask falls back to the whole-image mean so the output stays finite.

The four modes are now algebraically distinct:

| Mode | Lesion | Background |
| --- | --- | --- |
| `none` | image | image |
| `mask` | image | 0 |
| `lesion_focused` | image | whole-image mean |
| `mean` | image | **lesion-region mean** |

**Regression test:** `test_the_four_modes_are_pairwise_distinct` asserts that no
two modes produce the same tensor (`allclose`, atol 1e-6). This is the test that
would have caught the original defect.

### 3.2 B4 — Fusion compatibility (**verified, all modes supported**)

All four advertised modes (`concat`, `concat_gated`, `gated`, `attention`) run on
the decision-A (post-fusion 1-D attention) path. Measured, not assumed:

| Mode | Direct path shape | Split path shape | Direct ≡ split | Finite |
| --- | --- | --- | :---: | :---: |
| `concat` | `(3, 32)` | `(3, 32)` | **yes** | yes |
| `concat_gated` | `(3, 32)` | `(3, 32)` | **yes** | yes |
| `gated` | `(3, 32)` | `(3, 32)` | **yes** | yes |
| `attention` | `(3, 32)` | `(3, 32)` | **yes** | yes |

`gated` and `attention` operate on the two feature sources separately, so
`forward_from_concatenated()` splits the attended concatenated vector back into
its image and metadata halves first. Unsupported values are rejected at
construction time by `_validate_configuration()` — nothing is silently accepted.

### 3.3 Review findings B1–B4, I1–I7 — status

| ID | Finding | Status | Where |
| --- | --- | --- | --- |
| **B1** | Grad-CAM script | **Fixed** | `scripts/generate_gradcam_examples.py` — imports resolve; uses the real `evaluation.evaluate.load_model` API and the real `SkinCancerDataset` constructor (`frame`, `preprocess_config`, `train`, `metadata_encoder`); the module imports cleanly under `importlib` in the verification run. No claim of spatial precision is made. |
| **B2** | Metadata aliases | **Fixed** | `data/metadata.py::normalise_field_aliases` — one unambiguous direction (**source column → canonical field**), multiple source aliases per canonical field supported (`{"age_approx": "age", "age": "age"}`), no list is stringified into a dictionary key, ISIC `age_approx` maps to canonical `age`, HAM10000 + ISIC2019 schemas both handled. |
| **B3** | EfficientNetV2-L mandatory | **Fixed** | see §2.3 |
| **B4** | Fusion compatibility | **Fixed** | see §3.2 |
| **I1** | Duplicate `grad_clip_norm` | **Fixed** | one declaration in `TrainerConfig`; an AST-based test asserts no field is declared twice |
| **I2** | Duplicate imports in `data/metadata_join.py` | **Fixed** | the second `from data.location import (...)` block was removed |
| **I3** | Duplicate missing-annotation warning | **Fixed** | emitted exactly once |
| **I4** | Duplicate split-frame comment | **Fixed** | the `# -- split frames` comment appears once |
| **I5** | `segmentation_blend` unused / not meaningful | **Fixed in this phase** | see §3.1 — the `mean` mode was still the identity before this phase |
| **I6** | `architecture_version` misleading | **Fixed** | it is the authoritative switch: version 1 = legacy pre-fusion CBAM, version 2 = decision-A post-fusion 1-D attention; a version/position contradiction is rejected |
| **I7** | `<UNMAPPED>` / `<UNKNOWN>` / `<MISSING>` | **Fixed** | `data/location.py` maps them to reserved *states*; the categorical vocabulary allocates slots 0/1/2 for them and every ordinary anatomical category is indexed after them |

### 3.4 Additional defect found and fixed in this phase

**`training/train_unet.py` read a configuration key that does not exist.**

```python
allow_amp=bool(config.get("hardware.amp", True)),   # key: hardware.amp
```

Every configuration file defines **`hardware.allow_amp`**, not `hardware.amp`.
The key therefore never existed, and the `True` default silently forced AMP
**on** regardless of the configuration — so the documented `allow_amp: false`
had no effect on the segmentation stage. The fix reads the documented key and
honours a stage-specific `unet_training.amp` override. This mattered directly
for Phase 6: the GTX 1070 measurement showed AMP is *slower*, and the config
could not previously express that preference.

---

## 4. Phase 3 — ISIC 2018 Task 1 U-Net data pipeline

### 4.1 Dataset and mask audit (measured, all 2594 pairs)

| Measurement | Value |
| --- | --- |
| Task 1-2 input images (`.jpg`) | **2594** |
| Task 1 ground-truth masks (`.png`) | **2594** |
| Image IDs matched to mask IDs | **2594 (100 %)** |
| Images without a mask | **0** |
| Masks without an image | **0** |
| Duplicate image IDs | **0** |
| Duplicate mask IDs | **0** |
| **Image/mask shape mismatches** | **0** |
| Masks whose values are exactly `{0, 255}` | **2594 (100 %)** |
| Non-binary masks | **0** |
| Empty masks (0 positive pixels) | **0** |
| Masks covering ≥ 98 % of the image | 3 |
| Unreadable files | **0** |

Mask filename convention: `ISIC_xxxxxxx_segmentation.png` → matched to
`ISIC_xxxxxxx.jpg` by stripping the `_segmentation` suffix.

**Mask positive-ratio statistics** (fraction of positive pixels):

| min | p05 | median | mean | p95 | max | n |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.002977 | 0.015467 | 0.138084 | 0.214021 | 0.651781 | 0.986650 | 2594 |

The distribution confirms the expected foreground/background imbalance, which
is why the Dice term is combined with BCE in the `dice_bce` loss.

Image dimensions vary widely (208 distinct shapes; from `(576, 767)` to
`(4439, 6688)`), so resizing to 224×224 is mandatory and the mask must be
resized with **nearest-neighbour** interpolation — never bilinear.

### 4.2 The audited classification manifest does **not** contain ISIC 2018

| Measurement | Value |
| --- | --- |
| Manifest rows | 21,219 |
| Dataset values | `ISIC2019` (11,207), `HAM10000` (10,012) |
| Manifest rows from ISIC2018 | **0** |
| Manifest split values | `train` 15,024 · `test` 3,118 · `validation` 3,077 |

`AUDITED_MANIFEST_DATASETS = ("HAM10000", "ISIC2019")`. The segmentation
corpus is entirely disjoint from the classification manifest by construction.
The audited manifest was **not modified**.

### 4.3 Cross-corpus leakage — measured

ISIC 2019 reuses part of the ISIC 2018 corpus, so the segmenter's training data
was checked against the classifier's data at both the id and the content level.

| Check | Result |
| --- | --- |
| Task 1 images also present in the ISIC 2019 raw corpus (by id) | 772 |
| … of which **byte-identical** (same SHA-256) | **772** |
| … same id but different bytes | 0 |
| Task 1 ∩ Task 3 (ISIC 2018 classification images) | 0 |
| **Task 1 images appearing in the audited classification manifest** | **1** (`ISIC_0012758`) |
| … and which split it is in | `train` (not validation, not test) |
| **Task 1 images appearing in the reserved internal holdout** | **0** |

**Conclusion:** the segmenter will have seen exactly **one** image that the
classifier also uses, and that image is in the classifier's *training*
partition. The reserved internal holdout is **completely untouched** by the
segmenter, so it remains a valid final evaluation for the pipeline as a whole.
This overlap is quantified in the split artifact's provenance rather than
left implicit.

### 4.4 Reproducible segmentation split (new artifact)

**`scripts/create_segmentation_split.py` → `data/splits/segmentation_split_v1.csv`**

The segmentation split is a **separate, derived artifact** with its own
SHA-256. It is *not* derived from the classification manifest, because that
manifest cannot express the grouping the segmenter needs.

**Three leakage paths are closed:**

1. **Near-duplicate images.** The project's own perceptual-hash inventory
   (`reports/dataset_inspection/image_phash_inventory.csv`) covers all 2594
   Task 1 images. Images sharing a perceptual hash are near-identical, so they
   are grouped together. The inventory yields **2589 groups for 2594 images** —
   5 groups hold 2 images each. All 5 pairs stay in the same split.
2. **Shared lesion.** ISIC 2019 ships a `lesion_id` per image and the Task 1
   images are a subset of that corpus, so the lesion id is looked up and the
   whole lesion kept in one split (a union-find merges a lesion's phash
   groups). Coverage: 1 Task 1 image has a lesion id — ISIC 2019's metadata
   has a lesion id for only 771 of the 772 shared images, and 1822 Task 1
   images are absent from the ISIC 2019 metadata altogether.
3. **Cross-corpus overlap with the classifier.** Quantified in §4.3 and
   flagged per row in the artifact (`in_classification_manifest`).

| Property | Value |
| --- | --- |
| Images | 2594 |
| Train / validation | **2205 / 389** |
| Groups | 2589 |
| Train / validation groups | 2205 / 384 |
| Perceptual-hash groups | 2589 |
| Multi-image perceptual-hash groups | 5 |
| Images with a lesion id | 1 |
| Images also in the classification manifest | 1 |
| Seed | 20261110 |
| Validation ratio | 0.15 |
| Artifact SHA-256 | `7b1d2218d525e5774c778dee885077f90b00af66348b1dc3e59af74a11870342` |

The grouping column is `split_group_id` (`seg:phash:<hash>`), the per-hash
column is `phash_group_id`, and the raw `lesion_id` is preserved. The artifact
also carries the SHA-256 of the phash inventory and of the audited manifest, so
its provenance is verifiable.

### 4.5 Segmentation preprocessing and augmentation

| Stage | Definition | Verification |
| --- | --- | --- |
| Mask resize | `cv2.INTER_NEAREST` | test asserts the mask equals an independently nearest-resized reference |
| Mask binarisation | `> 127` for `uint8` | mask values are exactly `{0.0, 1.0}` |
| Image resize | `cv2.INTER_LINEAR` to 224×224 | — |
| Image normalisation | ImageNet mean/std, `/255` | — |
| Train augmentation | flips, rotation, scale, translate, brightness, contrast, hue, saturation, random crop | Albumentations applies the **same** geometric transform to image and mask |
| Val augmentation | deterministic resize only | — |
| Hair removal / CLAHE / denoise | **not applied to masks** | masks are binary; a photometric filter would corrupt the target |

**Alignment verified:** the bright lesion block in the image and the mask
coincide — the test asserts that > 90 % of the mask lies inside the bright
region of the resized image.

### 4.6 Segmentation loss and metrics

**Loss** — `dice_bce` (the default), combining:

- Dice: `1 - 2|P ∩ G| / (|P| + |G|)` — directly optimises region overlap and
  is robust to the severe foreground/background imbalance;
- BCE on the logits — a per-pixel gradient signal even where the Dice term is
  nearly flat.

`dice` and `bce` are also selectable; an unknown name raises `ValueError`.

**Metrics** — `evaluation/segmentation_metrics.py`:
`dice_coefficient`, `iou_coefficient`, `pixel_accuracy`, `pixel_sensitivity`,
`pixel_specificity`, `compute_segmentation_metrics`, `batch_segmentation_metrics`.

Verified against manual computations: for `|P|=16`, `|G|=16`, `|P∩G|=9` the
Dice is `18/32` and the IoU is `9/23`. Two empty masks score 1.0 (not 0.0)
rather than dividing by zero. A shape mismatch raises `ValueError`.

---

## 5. Phase 4 — U-Net training pipeline preparation

**Prepared, not executed.** The pipeline already existed; this phase made it
consistent with the final configuration and closed the defects listed above.

| Component | Implementation | Status |
| --- | --- | --- |
| Dataset loader | `data/datasets.py::SegmentationDataset` (image, mask, sample_id) | ready |
| Split | `data/splits/segmentation_split_v1.csv` (new) | ready |
| Model config | `configs/model.yaml::segmentation` — `base_channels: 32`, `depth: 4`, `bilinear: true`, `attention: true`, `deep_supervision: false` | ready |
| Loss | `dice_bce` / `dice` / `bce` | ready |
| Optimizer | AdamW, `lr 1e-4`, `weight_decay 1e-4` | ready |
| Scheduler | cosine annealing, `T_max = epochs` | ready |
| Early stopping | `val_dice`, mode `max`, patience 8 | ready |
| Checkpointing | `best.pth` + `last.pth` (model, optimiser, scheduler, epoch, `best_dice`) | ready |
| Resume | `--resume <path>` restores weights, optimiser, scheduler, epoch, `best_dice` | ready |
| Logging | `train_unet.log` + `training_history.csv` + a per-epoch overlay figure | ready |
| Reproducibility | `seed_everything`, seeded DataLoader generator | ready |
| Dice / IoU reporting | every epoch (`val_dice`, `val_iou`, `val_pixel_accuracy`) | ready |
| Gradient accumulation | **added** — `unet_training.gradient_accumulation_steps` | added |
| Gradient clipping | **configurable** — `unet_training.grad_clip_norm` | added |
| Precision switch | **fixed** — `hardware.allow_amp` is now read correctly | fixed |

### Gradient accumulation semantics

The loss is scaled so that the accumulated gradient is the **mean** over the
effective batch, not the sum:

- a full micro-batch is scaled by `1 / accum_steps`;
- the **final partial micro-batch** of an epoch is scaled by
  `accum_steps / remaining_micro_batches`, so a short last batch is weighted
  correctly rather than over- or under-weighted.

The optimiser steps when `(step + 1) % accum_steps == 0` **or** the epoch ends,
so no sample is dropped. Gradient clipping is applied **once per optimiser
step**, not once per micro-batch, and the gradients are zeroed after each
step.

### The U-Net training command — **DOCUMENTED ONLY, NOT EXECUTED**

```powershell
cd F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid

# 0) (re)create the leakage-free segmentation split
.venv\Scripts\python.exe scripts\create_segmentation_split.py

# 1) train the U-Net segmenter  --  DO NOT RUN WITHOUT APPROVAL
.venv\Scripts\python.exe training\train_unet.py `
    --config configs\default.yaml `
    --device cuda `
    --batch-size 4 `
    --epochs 30 `
    --set `
      unet_training.batch_size=4 `
      unet_training.gradient_accumulation_steps=4 `
      unet_training.amp=false `
      unet_training.grad_clip_norm=1.0 `
      unet_training.split_file='data/splits/segmentation_split_v1.csv' `
      project.seed=20261110

# 2) resume after an interruption
.venv\Scripts\python.exe training\train_unet.py --resume runs\unet_<stamp>\checkpoints\last.pth

# 3) enable segmentation in the classifier (only after a checkpoint exists)
#    hybrid.use_segmentation: true
#    hybrid.unet_checkpoint: runs\unet_<stamp>\checkpoints\best.pth
```

**This command was not executed.** No U-Net checkpoint exists, so step 3 is
also not executable.

---

## 6. Phase 5 — Hybrid inference integration

All 8 verification checks pass. The chain
`image → preprocessing → U-Net mask → lesion-focused blending → EfficientNetV2-L → metadata encoder → feature fusion → 1D attention → seven-class prediction`
was exercised under `torch.inference_mode()`.

| Check | Result |
| --- | --- |
| Configuration resolves to the mandated architecture | `tf_efficientnetv2_l.in1k`, v2, `concat`, `vector_channel` @ `fused_vector`, `lesion_focused`, 7 classes |
| Real backbone identity | `tf_efficientnetv2_l.in1k`, 1280 features, 117,234,272 params |
| Trained U-Net checkpoint available | **NO — 0 candidates** |
| U-Net mask | `(2, 1, 224, 224)`, binary `{0, 1}` |
| Lesion-focused blending | matches `images*mask + per_image_mean*(1-mask)` exactly (`allclose`, atol 1e-5) |
| Blended tensor | `(2, 3, 224, 224)` |
| Classifier logits | `(2, 7)`, all finite, 7 classes |
| Metadata-present path | runs, finite, changes the logits |
| Metadata-absent path | runs, finite |
| Canonical class order | `MEL, NV, BCC, AKIEC, BKL, DF, VASC` |
| Preprocessing on a real ISIC 2018 image | `(767, 1022, 3)` → `(224, 224, 3)`, finite, normalised |
| Grad-CAM script imports | yes, `GradCAM` resolves |
| `train_unet.py` imports, CLI exposed | yes |

The backbone is stubbed in the *chain* test so the plumbing is verified
quickly on CPU; the real EfficientNetV2-L identity is verified separately
above with the actual 117 M-parameter model.

### Blocker — the segmentation path cannot be quality-validated

> **No trained U-Net checkpoint exists.** The segmentation-enabled path can be
> exercised *structurally* — the mask is produced, it is binary, it is the
> right shape, and the blending formula is verified — but **no claim about
> segmentation quality is possible**. A randomly initialised segmentor emits
> meaningless masks. The `hybrid.use_segmentation` flag therefore stays
> `false` and `hybrid.unet_checkpoint` stays `null`; the model *refuses* to
> build with segmentation enabled rather than silently using a random
> segmentor.
>
> The 772 Task 1 images that are byte-identical to ISIC 2019 images mean that,
> once the segmenter *is* trained, it will have seen images that the
> classifier also uses. §4.3 quantifies this precisely: 1 image, in the
> classifier's training partition, 0 in the holdout.

---

## 7. Phase 6 — GTX 1070 8 GiB readiness

### Measured hardware

| Property | Value |
| --- | --- |
| GPU | GeForce GTX 1070 |
| Total VRAM | **8192 MiB** |
| CUDA capability | 6.1 |
| torch | 2.4.1+cu118 |
| Hybrid model parameters | 117,921,211 (117.9 M) |
| U-Net parameters | 8,721,205 (8.7 M) |
| Model load allocation | 470.0 MiB |

### Measured inference latency and peak memory

**Hybrid model (EfficientNetV2-L + fusion + 1-D attention):**

| Batch | FP32 latency (mean) | FP32 peak alloc. | AMP latency (mean) | AMP peak alloc. | AMP vs FP32 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 40.478 ms | 480.5 MiB | 46.233 ms | 666.2 MiB | **14 % slower** |
| 2 | 41.242 ms | 492.1 MiB | 49.641 ms | 674.5 MiB | **20 % slower** |
| 4 | 57.106 ms | 512.3 MiB | 58.106 ms | 689.8 MiB | **2 % slower** |
| 8 | 100.745 ms | 554.8 MiB | 95.731 ms | 724.2 MiB | 5 % faster |

**U-Net segmentor (alone):**

| Batch | Latency (mean) | Per image | Peak alloc. |
| ---: | ---: | ---: | ---: |
| 1 | 17.602 ms | 17.602 ms | 547.7 MiB |
| 4 | 28.606 ms | 7.152 ms | 676.7 MiB |
| 8 | 52.206 ms | 6.526 ms | 847.5 MiB |
| 16 | 103.684 ms | 6.480 ms | 1225.8 MiB |

### The conservative configuration, justified by the measurement

| Setting | Value | Why |
| --- | --- | --- |
| **Precision** | **FP32** | AMP is *slower* at batch 1, 2 and 4 on this card, and uses ~31 % more memory. It only becomes marginally faster (5 %) at batch 8. FP32 is the evidence-based default, not a preference. |
| **Per-device batch size** | **4** | At batch 4 the hybrid forward pass peaks at 512 MiB and the U-Net at 677 MiB — roughly 7–8 % of the 8 GiB card. |
| **Gradient accumulation** | **4** | Restores an effective batch of 16 without raising the peak VRAM; the peak depends only on the per-device batch size. |
| **Effective batch size** | **16** | Matches the batch size the original recipe expected. |
| **Gradient clipping** | `1.0` | Configurable; applied once per optimiser step. |
| **Checkpointing** | `best.pth` + `last.pth` every epoch | The epoch, optimiser state and scheduler state are stored. |
| **Recovery** | `--resume runs/unet_<stamp>/checkpoints/last.pth` | Resumes at `epoch + 1` with the optimiser and scheduler restored. |

`configs/training.yaml::unet_training` now carries `batch_size: 4`,
`gradient_accumulation_steps: 4`, `amp: false`, `grad_clip_norm: 1.0`, and
`configs/model.yaml::segmentation` carries the U-Net geometry.

### Limitations — stated explicitly

> **Training fit in VRAM is NOT verified for the hybrid model.** The numbers
> above are **inference-only** measurements. A forward pass does not allocate
> the gradients, the optimiser state (AdamW keeps two FP32 moments — for 117.9 M
> parameters that is ~942 MiB alone) or the activation memory of the backward
> pass. The true training peak is substantially higher than the inference peak
> and **cannot be predicted from these measurements**.
>
> A training-memory test requires explicit training authorisation, which has
> **not** been granted for the classifier. The configuration above is
> conservative by design, but it is a *plan*, not a measurement.
>
> **Update (Phase B):** the *U-Net segmenter* has since been measured for
> training memory and **fits comfortably** — FP32 micro-batch 4 peaks at
> 1202 MiB reserved, 14.7 % of the card. The ceiling is batch 24–31; batch 32
> raises an out-of-memory error. See `training_memory_probe_report.md`. The
> limitation above therefore applies to the **EfficientNetV2-L hybrid only**.

---

## 8. Tests and results

### Test suite

| Run | Command | Result |
| --- | --- | --- |
| Baseline (before this phase) | `pytest tests -q` | **496 passed** in 597 s |
| After this phase | `pytest tests -q` | **534 passed** in 521 s |
| New: segmentation pipeline | `pytest tests/test_segmentation_pipeline.py -q` | **27 passed** |
| New: segmentation split | `pytest tests/test_segmentation_split.py -q` | **11 passed** |

The 27 + 11 new tests cover:

**Blend modes (11)** — every mode runs and is finite; the four modes are
pairwise distinct; `none` returns the image unchanged; `mask` zeroes the
background; `lesion_focused` matches the per-image-mean formula; `mean`
matches the lesion-mean formula and differs from the whole-image mean; `mean`
is finite for an empty mask; an unknown blend is rejected at construction.

**Segmentation dataset contract (6)** — the loader pairs every image with a
mask; the dataset returns a binary mask at the image size; the mask is resized
with **nearest** interpolation (verified against an independent reference);
the image and the mask stay geometrically aligned (> 90 % overlap); the
training mode applies the same geometric transform to both.

**Loss and metrics (7)** — the loss is finite and differentiable; a good
prediction scores lower than a bad one; the factory supports `dice_bce`/`dice`/
`bce` and rejects unknown names; Dice and IoU match manual computations; two
empty masks score 1.0; a shape mismatch raises; the batch metrics average.

**U-Net checkpoint round-trip (3)** — save/reload reproduces the output
exactly; the checkpoint stores the metadata a resume needs; the U-Net outputs a
single-channel map.

**Segmentation split (11)** — the artifact's columns; every row has a real
image and mask; only `train`/`val`; no duplicates; **no group straddles the
train/val boundary**; near-duplicate images stay together; the provenance
sidecar is consistent and records the leakage audit; **the reserved holdout
does not appear in the segmenter's data**; the split is not derived from the
audited manifest; the split is reproducible from its seed.

### Verification artifacts (written outside the repository)

| File | Contents |
| --- | --- |
| `F:\Thesis\_p2_phase1_baseline.json` | Git status, manifest digest, digests of 60+ split artifacts, checkpoint inventory |
| `F:\Thesis\_p2_checkpoint_audit.json` | All 12 checkpoints: SHA-256, stored architecture, parameter counts |
| `F:\Thesis\_p2_seg_audit.json` | The ISIC 2018 Task 1 audit (§4.1) |
| `F:\Thesis\_p2_overlap_audit.json` | The ISIC 2018 ↔ ISIC 2019 overlap and split-artifact audit |
| `F:\Thesis\_p2_leakage_audit.json` | The byte-level leakage audit (§4.3) |
| `F:\Thesis\_p2_lesion_groups.json` | Lesion-id coverage of the Task 1 corpus |
| `F:\Thesis\_p2_phash_coverage.json` | Perceptual-hash group analysis |
| `F:\Thesis\_p2_inference_verification.json` | The 8 Phase 5 checks |
| `F:\Thesis\_p2_gpu_readiness.json` | The Phase 6 measurements |
| `F:\Thesis\_p2_final_integrity.json` | The final digest check of the manifest, the holdout, the 12 checkpoints and the new artifacts |

### Final integrity check (after all changes)

| Artifact | SHA-256 | Status |
| --- | --- | --- |
| Audited manifest | `7d49ab5f…23c91a2` | **matches the documented digest** ✔ |
| Internal holdout | `33dc4c41…e47bf5` | unchanged ✔ |
| Segmentation split | `7b1d2218…1870342` | matches its provenance sidecar ✔ |
| Checkpoints | 12 / 12 | all recorded, none modified ✔ |

---

## 9. Exact changed files

### Modified (4)

| File | Change |
| --- | --- |
| `models/hybrid_model.py` | The `mean` blend is now a lesion-mean fill instead of the identity. |
| `configs/model.yaml` | Added `segmentation.attention`, `segmentation.deep_supervision`, and `hybrid.segmentation_blend` (documented, `lesion_focused`). |
| `configs/training.yaml` | Rewrote the `unet_training` block: `split_file`, `batch_size: 4`, `gradient_accumulation_steps: 4`, `amp: false`, `grad_clip_norm: 1.0`, and a comment stating that the U-Net geometry lives in `configs/model.yaml`. |
| `training/train_unet.py` | Uses the derived segmentation split (with a loud fallback to the classification split); added the module-level `pandas` import; added gradient accumulation with correct partial-final-batch weighting; added the configurable clip norm; **fixed the `hardware.amp` → `hardware.allow_amp` key**; the U-Net geometry now reads `segmentation.attention` / `segmentation.deep_supervision`. |

### Created (4)

| File | Purpose |
| --- | --- |
| `scripts/create_segmentation_split.py` | Derives the reproducible, leakage-free segmentation split with its own digest and provenance sidecar. |
| `data/splits/segmentation_split_v1.csv` | The split artifact (2594 rows). |
| `data/splits/segmentation_split_v1.provenance.json` | Its provenance: seed, group counts, overlap counts, source digests. |
| `tests/test_segmentation_pipeline.py` | 27 tests for the blend modes, the dataset contract, the loss, the metrics and the checkpoint round-trip. |
| `tests/test_segmentation_split.py` | 11 tests for the split artifact and the leakage guards. |

### Untouched (verified)

- `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` — SHA-256
  **re-verified after all changes**: `7d49ab5f…23c91a2`. ✔
- `data/splits/internal_holdout_v1.csv` — SHA-256 `33dc4c41…47bf5`. ✔
- `data/splits/internal_holdout_v1.provenance.json` — SHA-256 `c927355e…3e636ee4`. ✔
- All 12 checkpoints — SHA-256 recorded in `_p2_checkpoint_audit.json`, none modified. ✔
- All `runs/` and `reports/` experiment outputs. ✔
- `.env` / `.env.local` — never read, never printed, never modified. ✔
- No secrets were printed at any point.

### One incidental diff, disclosed

`reports/dataset_compatibility_report.json` shows a one-line change: a
`pytest-of-HP/pytest-0/…` temporary path became `pytest-8/…`. This is a
side effect of **running the test suite** (the report embeds the pytest
temporary directory), not an edit to any project logic. It was left in place
rather than hand-reverted, because hand-editing a generated report would
break the digest chain the report itself documents.

---

## 10. Remaining blockers

| # | Blocker | Impact | Resolution |
| --- | --- | --- | --- |
| **1** | **No trained U-Net checkpoint exists** | The segmentation-enabled path cannot be quality-validated. `hybrid.use_segmentation` must stay `false`. | Train the U-Net (§5 command) — **requires explicit approval**. |
| **2** | No EfficientNetV2-L classifier checkpoint exists | All 12 checkpoints are EfficientNetV2-S. The final architecture has no trained weights. | Train the hybrid classifier — **requires explicit approval**. |
| **3** | ~~Training VRAM fit is unverified~~ | **RESOLVED** by the Phase B training-memory probe. | See `training_memory_probe_report.md`: FP32 micro-batch 4 peaks at 1202 MiB reserved (14.7 % of the card, a 6.8× margin); the ceiling is batch 24–31. The classifier's own training memory remains unmeasured. |
| **4** | The segmenter will have seen 1 image the classifier also uses | A (single-image) contamination of the classifier's *training* partition. | Acceptable and quantified; **the holdout is uncontaminated**. Document it in the thesis. |
| **5** | The V1/V2/V3 test splits are exposed | Any metric on them is a *development* result. | Use `internal_holdout_v1.csv` for the single final evaluation. |
| **6** | 1822 Task 1 images have no ISIC 2019 lesion id, and 771 of the 772 shared images have none either | The lesion-level grouping is only weakly enforced for the segmentation split. | The perceptual-hash grouping (2589 groups) carries the duplicate protection instead; the lesion id is an additional, currently sparse, constraint. |

---

## 11. Recommendation

The project is **ready for a controlled training run** once approval is given.
The recommended order is:

1. **U-Net first** (§5 command) — the segmentation stage is the only part
   with no trained weights at all, and the classifier's segmentation ablation
   depends on it.
2. Verify the U-Net's `val_dice` on the derived validation split; only then
   set `hybrid.use_segmentation: true`.
3. **Hybrid classifier** with the conservative configuration from §7.
4. A single final evaluation on `internal_holdout_v1.csv`, once the model is
   frozen.

**Awaiting explicit training approval. No training has been started.**

---

## 12. Safety compliance

| Rule | Compliance |
| --- | --- |
| No U-Net training started | ✔ |
| No classifier training or fine-tuning started | ✔ |
| No optimiser step or backward pass executed | ✔ — all measurements under `inference_mode()` / `no_grad()` |
| No evaluation or tuning on the reserved holdout | ✔ — the holdout was only *read* to prove it is uncontaminated |
| Audited manifest not modified | ✔ — SHA-256 re-verified |
| Holdout not modified | ✔ — SHA-256 re-verified |
| Existing checkpoints not modified | ✔ — SHA-256 recorded for all 12 |
| No package installed or upgraded | ✔ |
| No commit, push, reset, stash or checkout | ✔ |
| `.env` / `.env.local` not modified, no secrets printed | ✔ |
| No development server started | ✔ |
| Non-training tests only | ✔ |
