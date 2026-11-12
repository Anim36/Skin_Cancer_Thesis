# Implementation Gap Analysis & Architecture Integration Audit

**Scope:** what must change, in which files, and what the technical risks are.
**Method:** source reading plus in-memory forward/backward probes against the
real modules on the GTX 1070. Nothing was modified.

---

## 1. Architecture integration audit

### 1.1 Target tensor flow and its feasibility

```
Image:
  Image (N,3,224,224) → Enhancement → U-Net Segmentation → EfficientNetV2 → Image Feature Vector (N,1280)

Metadata:
  Age + Gender + Lesion Location → Metadata Encoder → Metadata Feature Vector (N,64)

Fusion:
  (N,1280) ⊕ (N,64) → Feature Fusion → (N,256) → Attention → Dense Classifier → Softmax (N,7)

Explainability:
  Trained Classifier → Grad-CAM → Heatmap Overlay
```

Every arrow is feasible. The full shape trace, measured on the real modules:

| Stage | Tensor | Source | Status |
|---|---|---|---|
| Input | `(N, 3, 224, 224)` | `SkinCancerDataset` | exists |
| Enhancement | `(N, 3, 224, 224)` float32 | `PreprocessingPipeline` | exists |
| U-Net segmentation | mask `(N, 1, 224, 224)`, blended `(N, 3, 224, 224)` | `HybridSkinCancerModel.segment` / `apply_segmentation` | exists |
| EfficientNetV2 | `(N, 1280, 7, 7)` map, `(N, 1280)` pooled | `backbone.model.forward_features` / `forward_features` | exists |
| Attention (pre-fusion, current) | `(N, 1280, 7, 7)` | `CBAM` | exists |
| Metadata encoder | `(N, D) → (N, 64)` | `MetadataEncoderNetwork` | exists |
| Fusion | `(N, 1280 + 64) → (N, 256)` | `FusionLayer` | exists |
| **Attention (post-fusion, target)** | `(N, 256)` | — | **DOES NOT EXIST** |
| Dense classifier | `(N, 256) → (N, 128) → (N, 7)` | `ClassificationHead` | exists |
| Softmax | `(N, 7)` | `predict_proba` | exists |
| Grad-CAM | `(N, 7, 7)` heatmap → `(N, 224, 224)` | `GradCAM` | exists |

Parameter counts: 20.81 M (image only) / 20.84 M (with a 7-dim metadata input).
U-Net: 8.72 M.

### 1.2 The attention placement problem

**Requirement:** `Fusion → Attention → Dense Classifier`, with *spatial* and
*channel* attention, preserving tensor dimensions and gradient flow.

**Current implementation:** `Backbone → CBAM → pool → Fusion → Dense Classifier`.

**Verified incompatibility.** Applying the existing modules to a post-fusion
`(N, 256)` vector:

```
CBAM(256)             on (2, 256)  -> RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: [1, 1]
ChannelAttention(256) on (2, 256)  -> RuntimeError: ... but got input of size: [1, 1]
SpatialAttention(7)   on (2, 256)  -> RuntimeError: ... but got input of size: [2, 2]
```

The cause is structural, not incidental: `ChannelAttention` pools with
`AdaptiveAvgPool2d`/`AdaptiveMaxPool2d` and `SpatialAttention` computes
`torch.mean(x, dim=1, keepdim=True)` and `torch.max(x, dim=1, keepdim=True)` —
all of which assume a channel dimension with at least one spatial axis.

`HybridModelConfig.attention_apply_on` documents `"features" | "pooled" | "both"`,
but only `"features"` is implemented: `extract_image_features` raises
`ValueError` for any other value.

**Three candidate resolutions, all gradient-safe (measured):**

| Option | Mechanism | Spatial attention meaningful? | Cost |
|---|---|---|---|
| **A. Keep attention before fusion** | unchanged | yes, genuinely spatial on the 7×7 map | zero — but deviates from the stated architecture |
| **B. Channel-only attention post-fusion** | `(N,256)` → `(N,256,1,1)` → `ChannelAttention` → `(N,256)` | **no** — spatial attention is dropped | ~8 K params |
| **C. Projected-grid attention post-fusion** | `(N,256)` → Linear → `(N,C,H,W)` grid → `CBAM` → pool → `(N,256)` | yes, genuinely spatial on the grid | ~0.1–1 M params depending on grid |

Measured facts:
- Option B: `(4, 256) → weights (4, 256, 1, 1) → out (4, 256, 1, 1)`; gradient
  reaches the fused vector. Channel semantics preserved exactly.
- Option C: `(2, 256) → grid (2, 32, 4, 4) → attended (2, 32, 4, 4)`; gradient
  reaches the fused vector.
- The naive `(N, D, 1, 1)` trick applied to **full CBAM** is rejected: the
  spatial weight map has shape `(2, 1, 1, 1)` — a single spatial position — so
  the "spatial attention" collapses to a learned scalar gate.

**Recommendation:** implement the post-fusion attention as a **new module with
an explicit, documented choice of A/B/C**, keep the pre-fusion CBAM as a
configurable alternative, and make the position a first-class config field
(`attention.apply_on: pre_fusion | post_fusion`). Do not silently move the
existing module.

### 1.3 Gradient flow

| Path | Status |
|---|---|
| Image → backbone → CBAM → pool | verified, gradient flows |
| Image → backbone → fused → classifier | verified |
| Metadata → encoder → fusion → classifier | verified (metadata_dim=7 forward produced `(2,7)` logits) |
| Fused vector → post-fusion attention | verified in all three candidate forms above |
| U-Net → backbone | **broken by design** when `freeze_segmentation=True` — the segmenter is frozen and runs under `torch.no_grad()`, so no gradient reaches the U-Net from the classification loss. This is correct: the U-Net is trained separately. |
| Grad-CAM target layer | must remain a 4-D conv module. If attention moves post-fusion, `gradcam_target_layer()` must return `backbone.get_last_conv_module()` instead of the attention module. |

### 1.4 Other integration risks

| Risk | Detail | Mitigation |
|---|---|---|
| BatchNorm with batch size 1 | `ClassificationHead` and `MetadataEncoderNetwork` already switch BN to eval for batch 1 | already handled |
| Segmentation blending | `apply_segmentation` fills the background with the constant `0.2` — in **normalised** space, where 0.2 is not "black" but an arbitrary grey offset. The image has already been ImageNet-normalised by the pipeline, so `0.2` does not correspond to any meaningful colour. | Reconsider the blending: use a per-image mean, a learned mask, or crop to the lesion bounding box. Flag as a scientific design decision for Phase 3. |
| Segmentation is non-differentiable | `segment()` thresholds the sigmoid to a hard binary mask → zero gradient | acceptable for a frozen segmenter; document it |
| Frozen U-Net in eval mode | `_build_segmenter` calls `unet.eval()` and `segment()` restores the previous mode | correct |
| Checkpoint compatibility | `build_model_from_checkpoint_payload` reconstructs from the stored `model_config`; changing the architecture invalidates old checkpoints unless `model_config` is versioned | add an architecture version tag and refuse to load mismatched checkpoints with a clear error |
| `fusion.missing_metadata_fallback` | config key present but never read | wire it up or remove it |
| `metadata_dim` from the data | `HybridModelConfig.from_config` reads `metadata_dim` from the top-level config key, but `train_hybrid.py` overrides it from `prepared.metadata_encoder.output_dim` | the override is correct; keep it |
| `attention.apply_on: pooled/both` | documented but unimplemented | implement or narrow the documentation |

---

## 2. Gap analysis — component by component

### Gap 1 — Metadata never reaches the audited pipeline

**Severity: high. This is the main functional gap.**

`data/pipeline.py::prepare_data_from_audited_manifest` (lines 716–717):

```python
adapted["has_metadata"] = False
adapted["metadata"] = "{}"
```

and it returns `metadata_encoder=None` (line 872).

Meanwhile the data **is** available: HAM10000 and ISIC2019 metadata files carry
age, sex and localization with ≥98.3 % coverage on every audited row.

`data/loaders/isic2019.py` declares `metadata_columns = ()` — the ISIC2019
loader never extracts metadata even in the non-audited path, and its metadata
column names differ from the project's schema (`age_approx`,
`anatom_site_general`).

**Required change**

| File | Change |
|---|---|
| `data/loaders/isic2019.py` | `metadata_columns = ("age_approx", "sex", "anatom_site_general")` plus a mapping to the project field names (`age`, `sex`, `localization`) |
| `data/loaders/ham10000.py` | already correct (`("age", "sex", "localization")`) |
| `data/pipeline.py` | in `prepare_data_from_audited_manifest`, join the manifest to the per-dataset metadata files on `image_id`, populate `has_metadata` / `metadata`, and fit a `MetadataEncoder` on the **training split only** |
| `data/metadata.py` | support per-dataset field-name aliases (`age_approx` → `age`, `anatom_site_general` → `localization`, `gender` → `sex`) so one schema covers all sources |
| `configs/dataset.yaml` | `metadata.source_datasets: ["ham10000", "isic2019"]` |
| `configs/model.yaml` | keep `metadata_encoder.enabled: true` |

**Risk:** joining metadata to the manifest creates a second path that could
disagree with the audited split. Mitigation: the join must be by `image_id`
only, must not add/remove/change any row, and must not alter the `split`
column. A regression test must assert that the joined frame has exactly the
same rows and splits as the unjoined frame.

### Gap 2 — Attention cannot be applied after fusion

**Severity: high. Architectural, not a bug.**

Covered in §1.2. Requires a new module or a documented configuration of the
existing one, plus a new `attention.apply_on` value.

### Gap 3 — No U-Net checkpoint exists

**Severity: medium.** `hybrid.use_segmentation: false` and
`hybrid.unet_checkpoint: null`. The U-Net itself is complete and tested; it
simply has never been trained.

**Required change:** run `training/train_unet.py` on the 2,594 ISIC2018 Task 1
pairs, save to `checkpoints/unet/`, and set `hybrid.unet_checkpoint`.

**Constraint:** segmentation ground truth does not exist for the audited rows
(0 of 21,219). The segmenter must therefore be trained on ISIC2018 Task 1 and
applied as a **general-purpose** segmenter. The thesis must state this plainly.

### Gap 4 — Denoising is off by default

**Severity: low.** `preprocessing.denoise: false`. The target architecture
lists denoising as a component. Enabling it changes the input distribution, so
it must be justified by an ablation rather than switched on.

### Gap 5 — No correct/incorrect Grad-CAM example reporter

**Severity: low.** The mechanism exists (`GradCAM`, `GradCAMResult.save`).
What is missing is a script that selects samples by prediction correctness and
writes a figure per class with correct and incorrect cases side by side.

### Gap 6 — Dead configuration key

**Severity: low.** `fusion.missing_metadata_fallback: "learned_token"` is never
read. Either wire it into `FusionLayer` or remove it from the config.

### Gap 7 — No architecture version tag on checkpoints

**Severity: medium.** Once the architecture changes, the five existing
checkpoint sets become unloadable or, worse, silently loadable into a
different architecture. `build_model_from_checkpoint_payload` does
`load_state_dict(..., strict=True)`, which will fail loudly — good — but the
error message should say *why* (architecture version mismatch), not just list
missing keys.

---

## 3. What can be reused unchanged

| Component | Reuse |
|---|---|
| `models/efficientnetv2.py` | entirely, as-is |
| `models/classifier.py` | entirely, as-is |
| `models/losses.py` | entirely, as-is |
| `models/metadata_encoder.py` | entirely, as-is (both network and missing embedding) |
| `data/metadata.py` | the fit/transform logic, with field-alias support added |
| `data/preprocessing.py` | entirely, as-is |
| `data/augmentation.py` | entirely, as-is |
| `models/fusion.py` | the `FusionLayer`; add a post-fusion attention slot |
| `models/attention.py` | `ChannelAttention`, `SpatialAttention`, `CBAM` as the pre-fusion path; add a 1-D-capable variant |
| `models/unet.py` | entirely, as-is |
| `data/segmentation_dataset.py` | entirely, as-is |
| `training/train_unet.py` | entirely, as-is |
| `explainability/gradcam.py` | entirely, as-is |
| `data/pipeline.py` | the audited-manifest validation, class weights, and the loader construction; extend the metadata join |

**Estimated new code: roughly 400–600 lines across 6–8 files, plus tests.**
The project is genuinely close to the target architecture — the gap is
integration and data plumbing, not a rewrite.

---

## 4. File-level change list (proposed, not applied)

| # | File | Action | Phase |
|---|---|---|---|
| 1 | `data/metadata.py` | add per-source field aliases | 1 |
| 2 | `data/loaders/isic2019.py` | declare `metadata_columns` + alias map | 1 |
| 3 | `data/pipeline.py` | join metadata into the audited path; fit encoder on train only | 1 |
| 4 | `configs/dataset.yaml` | `metadata.source_datasets` | 1 |
| 5 | `configs/model.yaml` | `attention.apply_on` values; remove dead key | 7 |
| 6 | `models/attention.py` | add 1-D-capable channel attention / projected-grid CBAM | 7 |
| 7 | `models/hybrid_model.py` | support `post_fusion` attention; keep pre-fusion path | 7 |
| 8 | `models/hybrid_model.py` | architecture version tag + clearer mismatch error | 0 |
| 9 | `models/unet.py` | reconsider the `0.2` background fill (or document it) | 3 |
| 10 | `scripts/report_gradcam_examples.py` | **new** — correct/incorrect example figures | 9 |
| 11 | `tests/test_metadata_join.py` | **new** — join integrity, train-only fitting | 1 |
| 12 | `tests/test_attention_positions.py` | **new** — pre/post fusion equivalence and gradients | 7 |
| 13 | `tests/test_architecture_version.py` | **new** — checkpoint version guard | 0 |

---

## 5. Scientific-integrity constraints carried into the plan

1. The audited manifest is **read-only**. The metadata join must add a column
   or a parallel frame — never a row, never a split change.
2. The metadata encoder is fitted on the **training split only**.
3. The V1/V2/V3 test sets have already been exposed. Any final number must be
   reported as *not* an independent unbiased test result, and a fresh
   holdout protocol is needed for the final claim.
4. No accuracy claim may be made without an actual measured run.
5. ISIC2019 AK and SCC stay excluded; no AK→AKIEC mapping.
6. No patient ID may be invented; `lesion_id` is never called a patient ID.
7. PAD-UFES-20 stays out of primary training.
8. Segmentation performance is reported on ISIC2018 Task 1 only, with an
   explicit statement that no ground truth exists for the audited rows.
