# Complete Architecture Implementation Roadmap

**Target:** the full ten-component Pre-Defence architecture, in its intended
component sequence, as the final thesis model. No reduced or image-only variant.

**Revision:** v4 — supersedes the v3 roadmap of 2026-11-10.

**Status:** **implementation, verification and the review-fix cycle are complete.**
**No training has been started.** No checkpoint has been written. No push to
GitHub. The full test suite passes (496 passed, 0 failed). See
`reports/predefence_upgrade/implementation_report.md` for the delivered state,
the measured numbers and the complete file inventory.

**What remains is training and training-dependent work only** — see §11.

---

## 0. Supersession log — what changed and why

This section exists so that no reader mistakes an older instruction for a live
one. The two most important changes are listed first.

| # | Superseded instruction | Live instruction | Reason |
|---|---|---|---|
| **S1** | **D1/D2 = Option D**: spatial-domain fusion (project image features to a 7×7 map, broadcast projected metadata spatially, concatenate, project to a fused 256-channel 7×7 map) followed by 2-D CBAM on that map. | **Attention decision A**: `F_fused = Concat(F_img, F_meta)` on the **1-D** feature vectors, then a **1-D feature/channel attention** mechanism applied to that fused vector. | The user's final decision (A) explicitly supersedes the earlier Option-D approval. The wording of the final instruction is unambiguous: *"The latest final decision is A"* and *"Do NOT implement the previously approved Option D spatial-domain fusion followed by CBAM."* |
| **S2** | Backbone `efficientnetv2_s` / `tf_efficientnetv2_s`. | **`efficientnetv2_l` (EfficientNetV2-L) is mandatory.** No silent substitution of the -S variant. | The final instruction names EfficientNetV2-L as mandatory and forbids a silent fallback to -S. |

Two further points of clarification that are **not** changes of decision but
removals of ambiguity:

* **The existing CBAM implementation stays unchanged.** The instruction is to
  keep `models/attention.py` as it is. The consequence is that CBAM — a 2-D
  module — **cannot** be applied to a 1-D fused vector. The attention that
  operates on the 1-D fused vector is therefore a *separate, additive* 1-D
  channel-attention module. CBAM itself is neither modified nor repurposed.
* **The spatial-fusion machinery from Option D is removed from the live
  forward path**, not merely bypassed. `models/spatial_fusion.py` is deleted
  because leaving it in place would keep an approved-but-superseded design
  alive in the codebase and would let a future run silently pick it up.

Everything else in the v2 roadmap (D4 lesion-focused blend, D6 explicit
presence flag, D8 location harmonisation, B1 segmentation data blocker, B8
exposed-results rule) **remains in force**.

---

## 1. The target architecture, restated precisely

```
┌─ COMPONENT 1 ─ IMAGE ACQUISITION ────────────────────────────────────────┐
│  Dermoscopic image (N,3,224,224) + clinical metadata (the fields that    │
│  actually exist — see §3) for the same lesion                            │
└───────────────────────────────────────────────────────────────────────────┘
        │                                            │
        ▼                                            │
┌─ COMPONENT 2 ─ IMAGE ENHANCEMENT ────────────────┐ │
│  DullRazor hair removal → denoise → CLAHE →        │ │
│  normalize → resize 224×224 → (train-only aug)     │ │
└───────────────────────────────────────────────────┘ │
        │                                             │
        ▼                                             ▼
┌─ COMPONENT 3 ─ LESION SEGMENTATION ────────────────┐ │
│  U-Net (frozen, trained on ISIC2018 Task 1)        │ │
│  → binary lesion mask                              │ │
│  → LESION-FOCUSED BLEND (D4): lesion preserved,    │ │
│    background replaced by the per-image mean       │ │
│  → 224×224 geometry preserved                      │ │
└───────────────────────────────────────────────────┘ │
        │                                             │
        ▼                                             ▼
┌─ COMPONENT 4 ─ EFFICIENTNETV2-L ───────────────────┐ │
│  EfficientNetV2-L, ImageNet-pretrained (MANDATORY) │ │
│  → spatial map (N,1280,7,7) → pooled (N,1280)     │ │
└───────────────────────────────────────────────────┘ │
        │                                             │
        ▼                                             ▼
┌─ COMPONENT 6 ─ FEATURE FUSION ──────┐  ┌─ COMPONENT 5 ─ METADATA ENCODER ─┐
│  F_img  (N,1280)                    │  │  age, sex, location_normalized   │
│  F_meta (N,64)                      │  │  (+ the fields the data has)      │
│  CONCAT → F_fused (N,1344)          │  │  → MLP → (N,64)                  │
└──────────────────────────────────────┘  │  missing-value safe              │
        │                                └──────────────────────────────────┘
        ▼
┌─ COMPONENT 7 ─ FEATURE/CHANNEL ATTENTION (1-D) ──────────────────────────┐
│  1-D channel attention (SE-style) on the FUSED VECTOR (N,1344)            │
│  → ATTENDED (N,1344)   [dimension preserved, gradient preserved]        │
│  NOTE: the 2-D CBAM module is NOT applied here — a 1-D vector has no     │
│  spatial axis.  CBAM stays untouched and unused in this path.            │
└──────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Linear projection → (N,256)
┌─ COMPONENT 8 ─ DENSE CLASSIFICATION ────────────────────────────────────┐
│  FC(256→256) → BN → GELU → Dropout → FC(256→128) → BN → GELU → Dropout  │
│  → FC(128→7) = logits                                                     │
└──────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ COMPONENT 9 ─ SOFTMAX ────────────────────────────────────────────────┐
│  softmax → (N,7) probabilities, order MEL, NV, BCC, AKIEC, BKL, DF, VASC │
└──────────────────────────────────────────────────────────────────────────┘

┌─ COMPONENT 10 ─ GRAD-CAM ───────────────────────────────────────────────┐
│  Grad-CAM on the BACKBONE feature map (4-D, N,1280,7,7) → class-specific │
│  heatmap → overlay on the original image → correct & incorrect examples  │
└──────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Why Grad-CAM targets the backbone map

Under decision A the attention no longer operates on a 4-D map, so the
Grad-CAM target layer must be a genuine convolutional map. The backbone's
final feature map `(N, 1280, 7, 7)` is the only 4-D tensor still in the
forward path, so it becomes the Grad-CAM target. This keeps Component 10 a
real spatial explainability method rather than the uniform-heatmap fallback
that a 1-D vector would force.

The existing `explainability/gradcam.py` already handles both the 4-D map
case and the 2-D fallback case, so **no change is needed in that module** for
decision A; only the *selected target layer* changes.

---

## 2. Decision A — the accepted attention design

### 2.1 The mechanism

`F_fused = Concat(F_img, F_meta)` → `F_fused ∈ ℝ^{N×(D_img+D_meta)}`, then a
**1-D feature/channel attention** module:

```
z          = mean(F_fused)                     # channel descriptor, (N, C)
s          = σ(W₂ · δ(W₁ · z))                 # SE-style bottleneck, (N, C)
F_attended = F_fused ⊙ s                        # channel re-weighting
```

This is the squeeze-and-excitation channel-attention idea applied to a 1-D
feature vector instead of a 4-D feature map. It answers *"which fused feature
dimensions matter?"* — which is exactly the role Component 7 plays in the
Pre-Defence sequence.

### 2.2 Why the 2-D CBAM is not applied here

CBAM's spatial branch pools over the channel axis of a 4-D map. On a 1-D
vector there is no spatial axis, so applying CBAM would silently degenerate
it into channel attention *and* would raise a shape error. The instruction is
explicit: *"Keep the existing CBAM implementation unchanged if possible, but
do not apply 2D spatial CBAM directly to a 1D fused vector."* Both halves of
that instruction are honoured:

* `models/attention.py` → `ChannelAttention`, `SpatialAttention` and `CBAM` are
  **byte-for-byte unchanged**;
* the live path never calls CBAM on the fused vector.

### 2.3 Where the fused vector is projected

The fused vector has `D_img + D_meta` channels (1280 + 64 = **1344** with
EfficientNetV2-L). The classification head expects `fusion_dim` = 256 inputs.
The projection is therefore **after** the attention, so the attention operates
on the *full* concatenated signal rather than on an already-compressed one —
the attention sees every image and every metadata dimension.

```
F_fused   (N, 1344)
   ↓  1-D channel attention
F_att     (N, 1344)
   ↓  Linear(1344 → 256) + dropout
F_proj    (N, 256)
   ↓  classification head
logits    (N, 7)
```

### 2.4 The pre-fusion CBAM path is retained

The V1/V2/V3 checkpoints were trained with CBAM on the **backbone** feature
map, *before* fusion. To keep those checkpoints loadable and to preserve the
attention-position ablation axis, the legacy path stays available via
`attention.apply_on: features` and is exercised by the existing tests.

| Path | Fusion | Attention | Used by |
|---|---|---|---|
| **live (decision A)** | 1-D concat on vectors | 1-D channel attention **after** fusion | the final model |
| legacy (ablation) | 1-D concat on vectors | 2-D CBAM on the backbone map, **before** fusion | V1/V2/V3 checkpoints, attention-position ablation |

---

## 3. Metadata — the six requested fields against the real data

The instruction asks for six fields and requires that *"actual dataset
availability for every field"* be verified. It was verified against the raw
source files by a read-only probe over `data/raw` (52 863 files).

| Requested field | HAM10000 | ISIC 2019 | PAD-UFES-20 | Verdict |
|---|---|---|---|---|
| **Age** | `age` — 9 958/10 015 (99.4 %) | `age_approx` — 24 894/25 331 (98.3 %) | `age` — present | **AVAILABLE** |
| **Gender** | `sex` — 10 015/10 015 (100 %) | `sex` — 24 947/25 331 (98.5 %) | `gender` — present | **AVAILABLE** |
| **Lesion Location** | `localization` — 15 values, 100 % | `anatom_site_general` — 8 values, 89.6 % | `region` — present | **AVAILABLE** (two raw vocabularies + validated normaliser) |
| **Lesion Duration** | absent | absent | absent (no duration/evolution column) | **NOT AVAILABLE** |
| **Family History** | absent | absent | absent (only `skin_cancer_history` / `cancer_history`, which are *personal* history, not *family* history) | **NOT AVAILABLE** |
| **Skin Type** | absent | absent | `fitspatrick` — present | **NOT AVAILABLE in the audited datasets** (PAD-UFES-20 only, and PAD-UFES-20 is excluded from the manifest by design rule 7) |

### 3.1 The consequence, stated plainly

Three of the six requested fields — **Lesion Duration, Family History and
Skin Type** — **do not exist in any dataset that contributes rows to the
audited manifest** (HAM10000 and ISIC 2019). They are not fabricated, and
they are not imputed from a proxy. The model therefore runs on the **three
fields that genuinely exist**:

```
age  ·  sex  ·  location
```

where `location` is the validated `location_normalized` field, kept alongside
the two raw vocabularies (`location_ham`, `location_isic`) per D8.

Skin type is the one that could plausibly be *approximated* from the images,
but the instruction says **"Never fabricate missing metadata"**, so no
Fitzpatrick estimate is derived from the dermoscopy. The three missing
fields are recorded in the schema as **structurally unavailable** with an
explicit reason, so the thesis can state the limitation rather than hide it.

### 3.2 Schema

```
age                  numerical   age / age_approx
sex                  categorical sex / gender
location_ham         categorical raw HAM10000 localization vocabulary
location_isic        categorical raw ISIC2019 anatom_site_general vocabulary
location_normalized  categorical validated harmonisation (D8)
metadata_source      categorical which dataset contributed the record
```

The three unavailable fields (`lesion_duration`, `family_history`,
`skin_type`) are **not** in the encoder's feature schema. They are listed in
`data/metadata.py` as `UNAVAILABLE_FIELDS` with their reason, so the absence
is documented in code and testable.

### 3.3 The measured coverage on the audited manifest

After the join, measured on all 21 219 rows:

| Quantity | Value |
| --- | ---: |
| Rows joined to a clinical source row | 21 219 / 21 219 |
| Rows carrying usable metadata (`has_metadata`) | 21 210 / 21 219 |
| Rows carrying an **age** | 21 096 / 21 219 |
| Rows carrying a **sex** | 21 096 / 21 219 |
| Rows carrying a **usable normalised location** | 19 436 / 21 219 |
| HAM10000 location values mapped | 8 368 / 10 012 (83.6 %) |
| ISIC 2019 location values mapped | 11 068 / 11 207 (98.8 %) |
| Encoder output dimension | 17 |

Full audit with the raw-column evidence:
`reports/predefence_upgrade/metadata_availability_audit.md`.

---

## 4. Data blockers — the complete list

| # | Blocker | Severity | Resolvable? | Consequence |
|---|---|---|---|---|
| **B1** | **No ground-truth lesion mask for any of the 21,219 audited images.** ISIC2018 Task 1 has **2 594** real masks, but ISIC2018 contributes **zero** rows to the manifest. | **Critical** | **NO — data-blocked** | The U-Net must be trained on ISIC2018 Task 1 and applied as a general-purpose segmentor. Segmentation accuracy is reported on ISIC2018 Task 1 only. No claim of validated segmentation on the audited data. |
| **B2** | The audited manifest has **no metadata column**. | High | **Yes — done** | Resolved: the join in `data/metadata_join.py` attaches the clinical record by `image_id` without touching the manifest. |
| **B3** | `configs/dataset.yaml` restricted `metadata.source_datasets` to `["pad_ufes20"]`, which is not in the manifest. | High | **Yes — done** | Resolved: the join reads HAM10000 and ISIC2019 directly. |
| **B4** | ISIC2019's column names differ (`age_approx`, `anatom_site_general`). | High | **Yes — done** | Resolved by the alias map in `MetadataConfig.field_aliases`. |
| **B5** | HAM10000 `localization` (15 values) and ISIC2019 `anatom_site_general` (8 values) are different vocabularies. | Medium | **Partially** | Resolved by D8: two raw fields plus a validated `location_normalized`; ambiguous values become `<UNMAPPED>` and are counted. |
| **B6** | ISIC2019's 867 AK and 628 SCC images are excluded from the 7-class head, so AKIEC has only 327 rows, all from HAM10000. | Medium | **No — taxonomy** | Keep the exclusion. Report AKIEC's single-source diversity as a limitation. |
| **B7** | PAD-UFES-20 is not in the manifest. | By design | n/a | Stays excluded. **Consequence:** the only source of skin type, family history and any duration-like field is outside the training data. |
| **B8** | The V1/V2/V3 test splits are already exposed. | **Critical** | **No** | All V1/V2/V3 test numbers are *exposed development results*. The internal holdout is reserved for the single final evaluation. |
| **B9** | Three of the six requested metadata fields do not exist in the audited datasets (§3). | **Critical** | **NO — data-blocked** | The model uses age, sex and location. Duration, family history and skin type are documented as unavailable, never imputed. |

---

## 5. Technical design decisions (final)

| # | Decision | Ruling | Why |
|---|---|---|---|
| **D1** | Attention placement | **A — 1-D feature/channel attention on the concatenated vector, after the fusion** | The final decision; supersedes Option D |
| **D2** | Fusion geometry | **1-D vector concatenation** `F_fused = Concat(F_img, F_meta)` | Required by D1 |
| **D3** | Attention mechanism | **SE-style 1-D channel attention** (reduction 16) on `(N, 1344)` | The only mechanism whose semantics survive on a 1-D vector; the 2-D CBAM is left untouched and unused here |
| **D4** | Segmentation integration | **Lesion-focused blend: lesion preserved, background replaced by the per-image mean, 224×224 preserved** | The constant `0.2` fill is meaningless in normalised space; a per-image mean fill is principled |
| **D5** | Segmenter training data | **ISIC2018 Task 1 only, frozen in the hybrid model** | The only real masks available; freezing keeps the segmenter out of the classification loss |
| **D6** | `has_metadata` source | **Explicit flag from the dataset**, computed from the raw record | The old `abs().sum() > 0` inference was wrong: the encoder's no-metadata vector is not all-zero |
| **D7** | Architecture versioning | **`architecture_version` field** on the model config | Distinguishes the new architecture from V1/V2/V3; old checkpoints stay loadable via their stored config |
| **D8** | Metadata schema | **`location_ham` + `location_isic` + validated `location_normalized` + `metadata_source`** | Incompatible anatomical categories are never silently merged |
| **D9** | Backbone | **`efficientnetv2_l` (ImageNet-pretrained) is mandatory** | Explicit instruction; no silent fallback to -S |
| **D10** | Backbone memory strategy | **staged freezing + AMP + gradient accumulation** | EfficientNetV2-L is ~3× the parameter count of -S; the 8 GiB GTX 1070 needs it |

---

## 6. File-level implementation roadmap

### 6.1 Data layer

| File | Action | Detail |
|---|---|---|
| `data/metadata.py` | **MODIFY** | Add the `UNAVAILABLE_FIELDS` registry documenting *Lesion Duration*, *Family History* and *Skin Type* as structurally unavailable, each with its reason. Keep the alias map and the D8 location fields. |
| `data/metadata_join.py` | **MODIFY** | Keep the left-join by `image_id`; extend the coverage report to count each of the six requested fields explicitly, including the three that are structurally unavailable. |
| `data/pipeline.py` | **MODIFY** | Fit the encoder on the training split only (already done); record the per-field coverage in the run summary. |
| `data/datasets.py` | **MODIFY** | Emit the explicit `has_metadata` flag (already done) and collate it. |
| `data/location.py` | **NO CHANGE** | The D8 mapping and its validation rules are correct. |

### 6.2 Model layer

| File | Action | Detail |
|---|---|---|
| `models/attention.py` | **MODIFY (additive only)** | Keep `ChannelAttention`, `SpatialAttention` and `CBAM` **byte-identical**. Add `VectorChannelAttention` — the 1-D SE-style module — and extend `build_attention` with a `vector_channel` type. |
| `models/fusion.py` | **MODIFY** | The 1-D `FusionLayer` stays and gains the ability to expose the *raw* concatenated vector (pre-projection) so the attention can act on it. The `concat` type is the live path. |
| `models/hybrid_model.py` | **MODIFY — the core change** | New forward path: segmentation → backbone → image features → metadata encoder → **concat** → **1-D channel attention** → projection → dense → logits. `attention_after_fusion = True` for the live path. Update `gradcam_target_layer()` to return the backbone feature map. |
| `models/spatial_fusion.py` | **DELETE** | Option D is superseded. Keeping it would leave a live-but-wrong design in the tree. |
| `models/efficientnetv2.py` | **MODIFY** | Default to `efficientnetv2_l`; **remove the silent family fallback** so a missing -L checkpoint raises `PretrainedWeightsError` instead of degrading to another variant. Add gradient-accumulation support to the trainer. |
| `models/metadata_encoder.py` | **NO CHANGE** | Already correct: MLP, BatchNorm-safe at batch 1, learned missing embedding. |
| `models/classifier.py` | **NO CHANGE** | Already correct. |
| `models/unet.py` | **NO CHANGE** | U-Net is complete. |

### 6.3 Training / evaluation / explainability

| File | Action | Detail |
|---|---|---|
| `training/trainer.py` | **MODIFY** | Use the explicit `has_metadata` flag (done) and add gradient accumulation. |
| `training/train_hybrid.py` | **MODIFY** | Record `metadata_dim`, `architecture_version`, `attention_position`, `backbone_name` and the per-field metadata coverage in the run summary. |
| `evaluation/evaluate.py` | **MODIFY** | Support the new architecture via the stored `model_config`; expose the metadata field coverage in the evaluation report. |
| `explainability/gradcam.py` | **NO CHANGE** | The 4-D backbone-map path already works; only the selected target layer changes. |

### 6.4 Configuration

| File | Action | Detail |
|---|---|---|
| `configs/model.yaml` | **MODIFY** | `backbone.name: "tf_efficientnetv2_l"`; `attention.type: "vector_channel"`; `attention.apply_on: "fused_vector"`; `fusion.type: "concat"`; `hybrid.architecture_version: 2`. |
| `configs/dataset.yaml` | **MODIFY** | `metadata.source_datasets: ["ham10000", "isic2019"]`; the field-alias map; `preprocessing.denoise: true`. |
| `configs/training.yaml` | **MODIFY** | Batch size / gradient-accumulation settings sized for EfficientNetV2-L on 8 GiB. |
| `configs/default_v3.yaml`, `configs/dataset_v3.yaml` | **CREATE** | The frozen V3 configuration set for the new architecture. |

### 6.5 Tests

| File | Covers |
|---|---|
| `tests/test_predefence_architecture.py` | **REWRITE** | Decision A replaces the Option-D assertions: 1-D attention after the fusion, gradient into both branches, the 2-D CBAM not called on the fused vector, the legacy path still reproducing the old logits. |
| `tests/test_metadata_fields.py` | **NEW** | The six requested fields: three available, three documented as unavailable; the alias map; the coverage report; the presence flag. |
| `tests/test_vector_attention.py` | **NEW** | The 1-D channel attention: shape, gradient, that the weights are not degenerate, and that CBAM is untouched. |
| `tests/test_efficientnetv2l.py` | **NEW** | The backbone is -L and the silent family fallback no longer exists. |
| `tests/test_audited_manifest.py` | **MODIFY** | The obsolete `metadata_encoder is None` assertion is replaced by an explicit, reviewed assertion about the *new* expected behaviour. |

### 6.6 Existing tests that must keep passing

`test_audited_manifest.py` · `test_models.py` · `test_metadata.py` ·
`test_preprocessing.py` · `test_losses.py` · `test_end_to_end.py` ·
`test_end_to_end_pipeline.py` · `test_segmentation_and_splitting.py` ·
`test_training_evaluation.py` · `test_run_isolation.py` ·
`test_pre_training_safety.py` · `test_pretrained_weights.py` ·
`test_readiness_regressions.py` · `test_resume_reproducibility.py` ·
`test_datasets.py` · `test_duplicate_criterion.py`

---

## 7. Phased execution plan

| Phase | Scope | Training? | Status |
|---|---|---|---|
| **Phase 0** | Preservation, manifest digest, checkpoint inventory, metadata-availability audit | no | **done** |
| **Phase 1** | Metadata plumbing: join, aliases, explicit presence flag, six-field schema | no | **done** |
| **Phase 2** | Image enhancement pipeline (hair removal, denoise, CLAHE, normalize, 224×224) | no | **done** |
| **Phase 3** | U-Net segmentation integration (lesion-focused blend, D4) | **yes** | **code done, training NOT approved** |
| **Phase 4** | Backbone switch to EfficientNetV2-L + memory-efficiency measures | no | **done** |
| **Phase 5** | Metadata encoder wiring (dimension, coverage) | no | **done** |
| **Phase 6** | Feature fusion (1-D concat) | no | **done** |
| **Phase 7** | **Decision A: 1-D channel attention after fusion** | no | **done** |
| **Phase 8** | Dense classification and softmax | no | **done** |
| **Phase 9** | Grad-CAM target retarget + example generator | no | **done** |
| **Phase 10** | Ablation and validation experiments (segmentation on/off, metadata on/off, attention position) | **yes** | **NOT APPROVED** |
| **Phase 11** | Final evaluation on the reserved internal holdout + thesis reporting | **yes** | **NOT APPROVED** |

**Critical path:** 0 → 1 → 5 → 6 → 7 → 8 → 9 → 10 → 11.

**Status at the end of the review-fix cycle (2026-11-10, v4):**

| Verification | Result |
| --- | --- |
| Full test suite | **496 passed**, 0 failed (9 m 13 s) |
| Review-finding regression tests | 51 / 51 passed (B1–B4, I1–I7) |
| Gradient-accumulation tests | 12 / 12 passed |
| Checkpoint backward-compatibility tests | 31 / 31 passed |
| Final-architecture tests | 22 / 22 passed |
| Audited manifest digest | unchanged (`7d49ab5f…c91a2`) |
| Internal holdout digest | unchanged (`33dc4c41…47bf5`) |
| Preserved checkpoints | 12 / 12 intact, 0 changed |
| New training artefacts | none |
| `git diff --check` | exit 0, no whitespace errors |
| GPU peak memory (GTX 1070, 8 GiB) | 1.79 GiB with AMP backward, batch 4 |

**Every component below is implemented and tested.** The roadmap below records
what was built, not what is planned.

| # | Component | Implemented | Verified | Training-dependent part |
|---|---|---|---|---|
| 1 | Image acquisition | yes | yes | — |
| 2 | Image enhancement (hair removal, denoise, CLAHE, normalize, 224×224) | yes | yes | — |
| 3 | U-Net lesion segmentation + lesion-focused blend | yes | yes (blend modes) | **U-Net weights** |
| 4 | EfficientNetV2-L backbone | yes | yes (identity, 117.2 M params, feature dim 1280) | fine-tuning |
| 5 | Metadata encoder (age, gender, location) | yes | yes | — |
| 6 | Feature fusion (1-D concat) | yes | yes (all four modes) | — |
| 7 | 1-D feature/channel attention after fusion | yes | yes (gradients reach attention and both branches) | — |
| 8 | Dense classification + softmax | yes | yes (7 logits, canonical order) | — |
| 9 | Grad-CAM on the backbone map | yes | yes (class-specific, gradient verified) | needs a trained model |
| 10 | Training / validation / evaluation / reporting | yes (code) | yes (non-training checks) | **training runs** |
| 11 | Ablations and the final holdout evaluation | code only | — | **training + holdout** |

---

## 8. Hardware plan for EfficientNetV2-L on the GTX 1070 (8 GiB)

The card is a **GTX 1070, 8.0 GiB, Pascal**. Pascal supports AMP fp16 but not
bf16, and it has no Tensor Cores; the practical levers are therefore
**activation memory**, **batch size** and **gradient accumulation**.

| Lever | Setting | Rationale |
|---|---|---|
| Batch size | **4** with **gradient accumulation 4** → effective 16 | Keeps the activation footprint low while preserving the effective batch size the training recipe expects |
| AMP | **enabled**, float16 | Halves activation memory; supported on Pascal |
| Backbone freezing | **staged** — frozen for the first epochs, then the last blocks unfrozen | EfficientNetV2-L has ~118 M parameters; full fine-tuning from step 0 is both slow and memory-hungry |
| Segmenter | **frozen**, excluded from the optimiser | Trained separately; keeps its activations out of the backward graph |
| `num_workers` | **4** | 8 cores; DullRazor + CLAHE are CPU-bound, so the dataloader is the real bottleneck |

EfficientNetV2-L has `num_features = 1280` and a `7×7` feature map at
`224×224`, so the spatial geometry matches the previous backbone exactly and
the Grad-CAM target layer is unchanged in shape.

**No training is started to test this.** The plan was validated by a
**non-training forward/backward memory probe** on the real GPU, repeated in the
review-fix cycle with the **pretrained** backbone. The measured results:

| Precision | Batch | Forward peak | Forward+backward peak | Fits in 8 GiB |
| --- | ---: | ---: | ---: | :---: |
| fp32 | 4 | 0.95 GiB | 1.41 GiB | yes |
| fp32 | 16 | 1.16 GiB | — | yes |
| amp-fp16 | 4 | 1.09 GiB | 1.79 GiB | yes |
| amp-fp16 | 16 | 1.12 GiB | — | yes |

The largest batch that fits is **16 in both precisions**, leaving more than
5 GiB of headroom, so the `batch_size: 4` × `gradient_accumulation_steps: 4`
plan is comfortably within the measured limit. Full report:
`reports/predefence_upgrade/gpu_compatibility.md`.

**A measurement artefact was identified and corrected.** An earlier probe
reported non-finite AMP logits. The cause was the *randomly initialised*
backbone, whose activations reach an absolute maximum of 2.5 × 10¹⁰ — far
outside the fp16 range of 65,504. With the real ImageNet weights the maximum
activation is **1.44** and every AMP logit is finite. The overflow was an
artefact of the initialisation, not a property of the architecture.

The probe did **not** include the frozen U-Net, because no trained segmenter
exists yet. The probe must be repeated with a segmenter checkpoint loaded
before training is approved.

---

## 9. Preserved artefacts (must be unchanged at every phase boundary)

| Artefact | Verification |
|---|---|
| `master_dataset_manifest_split_v1.1.csv` | SHA-256 `7d49ab5f…c91a2` re-checked at the start and end of every data-touching phase |
| 12 checkpoints under `runs/` | untouched; new runs go to new directories |
| 52 863 raw dataset files | untouched; originals never overwritten |
| `reports/dataset_inspection/` | untouched |
| `reports/audit_evidence/` | untouched |
| `scripts/audit/` | untouched |
| `requirements.txt`, `.env`, environment variables | untouched |

---

## 10. Internal holdout (B8)

| Property | Value |
|---|---|
| Artifact | `data/splits/internal_holdout_v1.csv` |
| Artifact SHA-256 | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` |
| Source manifest SHA-256 | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` |
| Derived from | the `train` partition only |
| Rows | 2 254 holdout / 15 024 source |
| Seed | 20261109 |
| Grouping | `split_group_id` (lesion) — group-aware, stratified |

**Rules of use.** The audited manifest is not modified. The holdout is
reserved for the single final evaluation of the frozen model. It must **not**
be used for model selection, hyper-parameter search, threshold tuning or
early stopping. It must **not** be inspected while the model is still being
developed. The V1/V2/V3 test results are **exposed development results** and
are labelled as such wherever they appear.

**This is an internal holdout. It is NOT external validation and it is NOT
patient-independent.** No patient identifiers exist in this dataset; the
grouping is by **lesion**.

---

## 11. Approval status

| Scope | Status |
|---|---|
| Planning and documentation | **Approved and delivered** |
| Code implementation, static checks, unit/integration tests | **Approved — proceeding** |
| Non-training GPU compatibility checks | **Approved — proceeding** |
| **Phase 3 U-Net training** | **NOT APPROVED** |
| **Phase 10 ablation / classifier training** | **NOT APPROVED** |
| **Phase 11 final evaluation run** | **NOT APPROVED** |
| Push to GitHub | **NOT PERFORMED** |

**Training gate.** No training loop may be started: not
`training/train_unet.py`, not `training/train_hybrid.py`, not
`training/ablation_study.py`, not `training/hyperparameter_search.py`.

**Reporting commitment.** Every changed and created file is reported with its
test result. No accuracy figure is stated without a measured run; no 90 % or
95 % claim appears anywhere in the deliverables. No claim of external
validation or patient-independent evaluation appears anywhere.
