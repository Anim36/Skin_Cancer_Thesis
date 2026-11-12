# Pre-Defence Upgrade — Implementation Report

**Date:** 2026-11-10 (review-fix cycle)
**Repository:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Branch:** `main` at `42a92fb` — **no commit was made, nothing was staged, nothing was stashed, nothing was pushed.**

**Training status:** **no training was started.** No U-Net training, no classifier
training, no fine-tuning, no ablation training, no optimiser step on real data, no
new checkpoint written.

---

## 1. Modified files

| File | What changed in this cycle |
| --- | --- |
| `configs/dataset.yaml` | `field_aliases` rewritten in the canonical **source column → canonical field** direction; `denoise` block annotated with the legacy-distribution warning |
| `configs/dataset_v3.yaml` | same `field_aliases` rewrite |
| `configs/model.yaml` | `backbone.name` → `tf_efficientnetv2_l.in1k` |
| `configs/training.yaml` | `gradient_accumulation_steps` and the effective-batch-size comment |
| `data/metadata.py` | **added** `normalise_field_aliases()`; `MetadataConfig.field_aliases` documented as source→canonical; `encode_metadata_row` now resolves the canonical field first and falls back to any of its source aliases; **added** `UNMAPPED_TOKEN`; the categorical vocabulary now reserves three slots for the special states instead of treating them as ordinary categories |
| `data/metadata_join.py` | removed the duplicated `from data.location import (...)` block (I2); removed the duplicated missing-annotation warning (I3) |
| `data/pipeline.py` | removed the duplicated `# -- split frames` comment (I4) |
| `models/efficientnetv2.py` | **added** `DEFAULT_BACKBONE_NAME = "tf_efficientnetv2_l.in1k"` and `REQUIRED_VARIANT_TOKEN = "l"`; `BackboneConfig.name` and `BackboneConfig.from_config` default to the mandated identifier; `_resolve_model_name` is now strict about the size variant and an unspecified size resolves only within `-l`; **added** a construction-time guard that refuses a resolved model whose variant differs from the requested one; the `PretrainedWeightsError` hint now names `tf_efficientnetv2_l.in1k` |
| `models/fusion.py` | **added** `split_concatenated()` and a rewritten `forward_from_concatenated()` that supports **all four** fusion modes (`concat`, `concat_gated`, `gated`, `attention`) on the decision-A path |
| `models/hybrid_model.py` | `backbone_name` → `DEFAULT_BACKBONE_NAME`; `HybridModelConfig.from_config` no longer falls back to `efficientnetv2_s`; **added** `_validate_configuration()` (attention position, attention type vs. position, fusion type, segmentation blend, architecture version, version-1/position contradiction); `architecture_version` now *drives* the attention position instead of being decorative; `segmentation_blend` now actually controls the blend (`lesion_focused` / `mask` / `mean` / `none`); `build_model_from_checkpoint_payload` **infers** `architecture_version` for the legacy checkpoints that do not store it |
| `training/trainer.py` | removed the duplicate `grad_clip_norm` declaration (I1); the gradient-accumulation block documents the effective batch size; the `TrainerConfig` docstring states `effective_batch_size = batch_size × gradient_accumulation_steps` |

## 2. Created files

| File | Purpose |
| --- | --- |
| `configs/dataset_legacy_v1.yaml` | the **legacy** preprocessing distribution (`denoise: false`) that the V1/V2/V3 checkpoints were trained with |
| `configs/default_legacy_v1.yaml` | a complete legacy entry point: legacy preprocessing + legacy batch size 16, so the old experiments stay reproducible |
| `tests/test_review_findings.py` | 51 regression tests, one per review finding (B1–B4, I1–I7) |
| `tests/test_gradient_accumulation.py` | 12 tests for accumulation, partial batches, step count, clipping, scheduler interaction and gradient zeroing |
| `tests/test_checkpoint_compatibility.py` | 31 tests: all 12 checkpoints intact, load with `strict=True`, run a forward pass, rebuild the legacy graph; manifest and holdout digests |
| `tests/test_final_architecture.py` | 22 tests: 1-D attention, gradient propagation to the attention and to both branches, classifier output, canonical class order, Grad-CAM class specificity, end-to-end inference |
| `reports/predefence_upgrade/implementation_report.md` | this report |

## 3. Deleted files

| File | Note |
| --- | --- |
| `models/spatial_fusion.py` | the superseded Option D spatial-domain fusion. It was deleted in the previous cycle and was **never committed**, so it does not appear in the Git diff. |

## 4. Every review finding, fixed or not

### Blocking bugs

| ID | Status | What was done |
| --- | --- | --- |
| **B1** — Grad-CAM script | **Fixed** | `from utils.checkpoints import load_model` → `from evaluation.evaluate import load_model` (the module `utils/checkpoints.py` does not exist). `SkinCancerDataset(..., pipeline=...)` → `SkinCancerDataset(..., preprocess_config=...)`, which is the real constructor parameter. The script now imports cleanly (`import scripts.generate_gradcam_examples` succeeds) and the import plus the API compatibility are asserted by a test. |
| **B2** — metadata aliases | **Fixed** | One unambiguous direction: **source dataset column → canonical project field**. `normalise_field_aliases()` accepts both spellings and expands the list form instead of stringifying it — `{"age": ["age", "age_approx"]}` now becomes `{"age": "age", "age_approx": "age"}` (previously it produced the literal key `"['age', 'age_approx']"`, which could never match a column). ISIC-style `age_approx` maps to the canonical `age`; HAM10000 (`age`, `sex`, `localization`) and ISIC2019 (`age_approx`, `gender`, `anatom_site_general`) are both covered; the location aliases map to `location_ham` and `location_isic`. Regression tests cover the aliases, the missing values and the conflicting-source case. |
| **B3** — mandatory EfficientNetV2-L | **Fixed** | The mandated identifier is `tf_efficientnetv2_l.in1k`. `BackboneConfig.name`, `BackboneConfig.from_config({})`, `HybridModelConfig.backbone_name`, `HybridModelConfig.from_config({})` and the baseline builder all resolve to it — none of them can select `efficientnetv2_s` any more. `_resolve_model_name` keeps the size variant fixed: an `-l` request may only resolve to an `-l` checkpoint, and a name with *no* size token resolves only within `-l`. A construction-time guard rejects any resolved model whose variant differs from the requested one. Verified identity: `model_name = tf_efficientnetv2_l.in1k`, `feature_dim = 1280`, **117,234,272 parameters** (≈118 M, versus ≈21 M for `-S`), and the feature dimension is read from `model.num_features` rather than assumed. |
| **B4** — fusion compatibility | **Fixed** | All four advertised modes now run on the decision-A path. `gated` and `attention` operate on the two feature sources separately, so `forward_from_concatenated()` splits the attended concatenated vector back into its image and metadata halves before applying them. A test asserts that the split path is numerically identical to the direct path for every mode. Unsupported values are rejected at construction time by `_validate_configuration()`. |

### Other findings

| ID | Status | What was done |
| --- | --- | --- |
| **I1** — duplicate `grad_clip_norm` | **Fixed** | The duplicate declaration in `TrainerConfig` is gone; a test parses the AST and asserts no field is declared twice. |
| **I2** — duplicate imports | **Fixed** | The second `from data.location import (...)` block in `data/metadata_join.py` is removed. |
| **I3** — duplicate warning | **Fixed** | The missing-annotation warning is emitted exactly once. |
| **I4** — duplicate comment | **Fixed** | The `# -- split frames` comment appears once. |
| **I5** — `segmentation_blend` unused | **Fixed** | The field now controls the behaviour. `lesion_focused` preserves the lesion and replaces the background with the per-image mean (decision D4); `mask` preserves the historical behaviour (background = 0); `mean` applies the mask only; `none` computes the segmentation but does not apply it. An unknown value is rejected at construction time. |
| **I6** — `architecture_version` misleading | **Fixed** | It is now the authoritative switch. Version 1 always uses the legacy pre-fusion CBAM position; version 2 uses the decision-A post-fusion position. A version/position contradiction is rejected. An unknown version is rejected. |
| **I7** — special location tokens | **Fixed** | `<MISSING>`, `<UNKNOWN>` and `<UNMAPPED>` are now reserved *states*: the categorical vocabulary allocates slots 0, 1 and 2 for them and every ordinary anatomical category is indexed after them. A value outside the vocabulary falls back to `<UNKNOWN>`. |

### Gradient accumulation

Twelve tests cover the required behaviour: accumulation greater than one, a partial
final batch (5 micro-batches with accumulation 2 → **3** optimiser steps, so no
data is dropped), the optimiser step count, gradient clipping (applied once per
optimiser step, not once per micro-batch), the scheduler interaction (the scheduler
advances **once per epoch**, so the accumulation does not change it and the
learning rate after an epoch is identical with and without accumulation), and the
zeroing of the gradients after every step.

**Effective batch size = `batch_size × gradient_accumulation_steps`.**
The shipped configuration is `batch_size: 4` with `gradient_accumulation_steps: 4`
→ **effective batch 16**, which is the batch size the original recipe expected,
while the activation footprint stays inside the 8 GiB card. This is documented in
the `TrainerConfig` docstring, in `configs/training.yaml` and asserted by a test.

### Denoising configuration

Changing `denoise: false` to `true` changes the input distribution, so the legacy
distribution is preserved explicitly rather than silently.

| Configuration | `denoise` | `batch_size` | accumulation | effective batch |
| --- | --- | --- | --- | --- |
| `configs/default.yaml` (final architecture) | `true` | 4 | 4 | 16 |
| `configs/default_legacy_v1.yaml` (V1/V2/V3) | `false` | 16 | 1 | 16 |

Every other preprocessing setting (image size, colour mode, interpolation, hair
removal and its method, CLAHE and its parameters, normalisation) is **identical**
between the two, and a test asserts that they stay identical. The legacy entry
point reproduces the old experiments exactly, including the old batch size.

## 5. Test results

**Full suite: 496 passed, 0 failed** (`pytest tests`, 9 m 13 s).

| Test file | Tests | Covers |
| --- | ---: | --- |
| `tests/test_review_findings.py` | 51 | B1, B2, B3, B4, I1–I7 |
| `tests/test_checkpoint_compatibility.py` | 31 | checkpoint integrity, strict loading, forward pass, legacy graph, digests |
| `tests/test_final_architecture.py` | 22 | 1-D attention, gradient propagation, classifier, class order, Grad-CAM, end-to-end |
| `tests/test_gradient_accumulation.py` | 12 | accumulation, partial batches, clipping, scheduler, gradient zeroing |
| `tests/test_predefence_architecture.py` (pre-existing) | 380 | the Pre-Defence feature set |

One pre-existing assertion was updated: `test_the_default_backbone_is_the_l_variant`
asserted the old `efficientnetv2_l` identifier. It now asserts the mandated
`tf_efficientnetv2_l.in1k`. The test's *intent* — that the default backbone is the
**-L** variant — is unchanged and strengthened.

**No test was weakened or deleted to obtain a passing result.**

### Network-dependent tests

The only tests that touch the network are those that load the ImageNet checkpoint.
The weights for `tf_efficientnetv2_l.in1k` are **already in the local Hugging Face
cache**, so they ran offline in this cycle and are not network-dependent in
practice. If the cache is cleared, the backbone tests that need the real weights
would require network access; the tests that use the randomly initialised backbone
(`pretrained=False`) and the stub backbone never do.

## 6. EfficientNetV2-L verification

| Property | Value |
| --- | --- |
| `timm` identifier | `tf_efficientnetv2_l.in1k` |
| Resolved `model_name` | `tf_efficientnetv2_l.in1k` |
| Size variant token | `l` |
| Feature dimension | **1280** (read from `model.num_features`, not assumed) |
| Backbone parameters | **117,234,272** |
| Full model parameters | **117,921,211** |
| Pretrained source | `timm/tf_efficientnetv2_l.in1k` |
| Weight fingerprint | `049d6eee229b4ab1` |

The silent cross-variant fallback is gone: an `-L` request resolves only to an
`-L` checkpoint, an unspecified size resolves only within `-L`, and a
construction-time guard raises `ValueError` if the resolved variant ever differs
from the requested one. The `-S` backbone remains loadable **only** when it is
explicitly configured, which is what keeps the twelve old checkpoints usable.

## 7. Metadata field availability

| Field | Available | Sources | Handling |
| --- | --- | --- | --- |
| Age | **yes** | HAM10000 (`age`), ISIC 2019 (`age_approx`) | encoded numerically with a median + missing indicator |
| Gender | **yes** | HAM10000 (`sex`), ISIC 2019 (`gender`) | encoded categorically |
| Lesion Location | **yes** | HAM10000 (`localization`), ISIC 2019 (`anatom_site_general`) | kept as `location_ham`, `location_isic` and `location_normalized` |
| Lesion Duration | **no** | — | not imputed, not fabricated; the reason is recorded in `REQUESTED_FIELDS` and reported as a warning |
| Family History | **no** | — | not imputed; PAD-UFES-20's `skin_cancer_history` is the patient's own history, not a family history, and PAD-UFES-20 is excluded from the audited manifest anyway |
| Skin Type | **no** | — | only PAD-UFES-20's `fitspatrick`, and PAD-UFES-20 is excluded from the audited manifest by design rule 7 |

Nothing is fabricated. The three unavailable fields are reported explicitly in the
run summary with the reason for their absence.

## 8. Segmentation limitations

The audited classification manifest has **no ground-truth segmentation masks**.
ISIC 2018 Task 1 contains 2,594 real masks, but it contributes **zero rows** to
the audited classification manifest.

* No mask is fabricated.
* **No Dice or IoU is reported for classification images**, because there is no
  ground truth for them.
* The U-Net training pipeline is prepared and runnable, but it has **not** been
  trained.
* The lesion-focused blend preserves the lesion region and replaces the
  background with the per-image mean, at 224×224.
* Segmentation-on and segmentation-off evaluation can be compared once a U-Net
  checkpoint exists. The segmenter currently refuses to be constructed without
  one (`RuntimeError` with the training command), so no untrained U-Net can
  silently enter the pipeline.

## 9. Grad-CAM verification

* The target layer is the **last convolutional layer of the EfficientNetV2-L
  backbone**, not the attention. Under decision A the attention is a 1-D module
  and therefore cannot produce a spatial heatmap; a heatmap that merely
  *renders* is not evidence of spatial precision, and the implementation does
  not claim any.
* The heatmaps are **class-specific**: explaining class 0 and class 3 on the
  same input produces different heatmaps (asserted by a test).
* The gradient genuinely reaches the target layer (the Grad-CAM hook records a
  non-zero gradient sum).
* The heatmap shape is `(N, 224, 224)`, the overlay `(N, 224, 224, 3)` and the
  probabilities `(N, 7)`; the heatmap is normalised to `[0, 1]`.
* The overlays are drawn on the original or segmented lesion image.
* **Stated limitation:** the spatial localisation comes from the *backbone*
  feature map. The final attention is vector-based, so it re-weights feature
  *dimensions*, not spatial positions. The heatmap therefore explains the
  backbone's spatial evidence, and the attention's contribution is visible
  only as a change in which feature dimensions dominate — not as a spatial
  mask.

## 10. GPU compatibility (no training)

Measured on the actual target hardware.

| Property | Value |
| --- | --- |
| GPU | NVIDIA GeForce GTX 1070, 8.00 GiB, capability sm_61 |
| Software | Python 3.12.4, PyTorch 2.4.1+cu118, cuDNN 90100 |
| Platform | Windows 10 Enterprise 10.0.17134 |

| Measurement | Peak memory |
| --- | --- |
| EfficientNetV2-L forward, batch 16, fp32 | **0.702 GiB** |
| Full model forward, batch 16, fp32 | **1.160 GiB** |
| Full model forward, batch 16, AMP fp16 | **1.116 GiB** |
| Backward pass, batch 4, fp32 | **1.407 GiB** |
| Backward pass, batch 4, AMP fp16 | **1.790 GiB** |
| U-Net forward, batch 4 | 1.117 GiB |
| U-Net + full model, batch 4 | **1.117 GiB** |

The peak stays well inside the 8 GiB card even at the effective batch of 16 with
accumulation. Gradients are available in both precisions (gradient sums
216,582 in fp32 and 221,554 in AMP).

**A correction to an earlier measurement.** A first probe reported non-finite
AMP logits. The cause was the **randomly initialised** backbone: its
activations reach an absolute maximum of 2.5 × 10¹⁰, far outside the fp16 range
of 65,504, so the overflow occurred inside the backbone before the attention was
ever reached. With the real ImageNet weights the maximum activation is **1.44**
and **every AMP logit is finite**. The earlier figure was an artefact of the
initialisation and is not a property of the architecture.

No trained U-Net checkpoint exists, so the U-Net figure is the **untrained
architecture footprint** only.

## 11. Artifact digests

| Artifact | SHA-256 | State |
| --- | --- | --- |
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | **unchanged**, matches the expected value |
| `data/splits/internal_holdout_v1.csv` | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` | **unchanged** |
| `data/splits/internal_holdout_v1.provenance.json` | unchanged | **unchanged** |
| `data/splits/internal_holdout_v1.README.md` | unchanged | **unchanged** |

The manifest is byte-identical to the audited original: 15,024 rows, with the
train partition the source of the holdout. Its rows, splits and digest are
untouched.

## 12. Holdout integrity

The holdout is a **derived artifact**, carved out of the manifest's `train`
partition with seed 20261109 and grouped by lesion (`split_group_id`):

```
source rows 15,024  =  fit rows 12,770  +  holdout rows 2,254
```

The correct invariant is therefore **not** "disjoint from the manifest" — the
holdout necessarily shares `image_id` values with the train partition it was
carved from. The invariant that was verified is the one that matters:

| Check | Result |
| --- | --- |
| holdout ∩ **fit** rows (train − holdout) | **0 shared** |
| holdout ∩ **val** rows | **0 shared** |
| holdout ∩ **test** rows | **0 shared** |
| holdout ∩ **fit** lesion groups (`split_group_id`) | **0 shared** |

There is no leakage across train, validation and holdout, at the image level and
at the lesion-group level. The holdout has its own digest and its own provenance
file recording the source manifest, the source digest, the seed and the class
distribution.

**No patient-level independence is claimed.** No patient identifiers exist in
this dataset; the grouping is by **lesion**.

**The V1/V2/V3 test results are exposed development results.** They must be
labelled as such wherever they appear.

**The new internal holdout is not external validation.** It is an internal
holdout carved from the training partition of the same datasets.

**No holdout was inspected or tuned against.** The holdout has not been used for
model selection, hyper-parameter search, threshold tuning or early stopping, and
it was not read while the model was being developed.

## 13. Confirmations

* **All 12 checkpoints remain intact.** Each file's SHA-256 was compared against
  the Phase 1 baseline recorded before any edit: **0 changed, 0 new, 0 missing.**
  All 12 load with `strict=True`, all 12 run a forward pass, and the 8 hybrid
  checkpoints rebuild the **legacy** graph (`attention_apply_on = "features"`,
  `architecture_version = 1`) rather than the new decision-A graph.
* **No training was started.** No U-Net training, no classifier training, no
  fine-tuning, no ablation training, no optimiser step on real data, no new
  checkpoint. The only backward passes performed were synthetic gradient probes
  on random tensors, which take no optimiser step and write nothing.
* **No GitHub push and no commit.** Nothing was committed, staged, stashed,
  reset, checked out or pushed. The index is unchanged; the stash list is empty.
* `git diff --check` returns **exit 0** — no whitespace errors. The only output
  is the standard LF→CRLF line-ending warning on Windows.
* The twelve checkpoints, the audited manifest and the holdout artifact are
  bit-for-bit unchanged.

## 14. What is deliberately left open

| Item | Why |
| --- | --- |
| U-Net training | **Not started.** Approval has not been granted, and the segmentation masks needed for training are in ISIC 2018 Task 1, which contributes no rows to the audited classification manifest. The training pipeline is prepared. |
| Classifier training and fine-tuning | **Not started.** Approval has not been granted. |
| Ablation experiments (segmentation on/off, metadata on/off, fusion modes) | **Not started.** They require training. The code paths they exercise are implemented and tested. |
| Holdout evaluation | **Not started.** The holdout is reserved for the single final evaluation of the frozen model and must not be inspected before then. |
| Dice / IoU for the classification images | **Not reported.** There is no ground-truth mask for them; reporting a number would require fabricating masks. |

## 15. Stop condition

**Training approval has not been granted and was not assumed.** All approved
non-training implementation and verification work is complete. The project is
stopped here and is waiting for an explicit, separate approval before any
training begins.
