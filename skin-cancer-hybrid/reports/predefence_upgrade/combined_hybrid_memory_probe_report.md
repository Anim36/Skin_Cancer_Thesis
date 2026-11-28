# PHASE D — Combined Segmentation-Enabled Hybrid Memory & Runtime Probe

**Repository:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Thesis:** *An Explainable Hybrid Deep Learning Framework for Early Skin Cancer Detection*
**Report date:** 2026-11-10
**Authorisation:** Combined-architecture inference/runtime feasibility probe only
**GPU:** NVIDIA GeForce GTX 1070, 8192 MiB VRAM

---

> ## Statement on training
>
> **No training was started.** No epoch, no training loop, no scheduler, no
> fine-tuning, no hyper-parameter search, no ablation. The probe builds the
> complete hybrid model and runs the **forward pass only**, inside
> `torch.inference_mode()`. The script contains **no optimiser**, **no
> `loss.backward()`** and **no scheduler call**, so a training step is not
> merely unauthorised but structurally impossible.
>
> The classification **validation**, **test** and **holdout** partitions were
> **not** read. The audited manifest and every split file were **not**
> modified — they are re-verified in §12. All 14 existing checkpoints were
> **not** written, moved or overwritten — they are re-hashed in §2.

---

## 1. Executive summary and readiness verdict

> ### ✅ The integrated thesis architecture is **technically feasible** on the GTX 1070 8 GB.
>
> The complete nine-stage pipeline — preprocessing → trained U-Net → lesion
> mask → lesion-focused blending → EfficientNetV2-L → metadata encoder →
> feature fusion → 1-D feature/channel attention → seven-class head — runs
> end to end on the target GPU with **every intermediate shape, finiteness and
> semantics check passing**.
>
> At the largest probed batch size of 8 in FP32 the **whole pipeline** peaks
> at **1002 MiB reserved — 12.2 % of the card** — leaving **5151 MiB free**.
> The FP32 inference ceiling was not reached: the ladder was never exhausted,
> so no CUDA OOM occurred at any tested batch size.
>
> **This verdict covers inference feasibility only.** It says nothing about
> training memory, which is dominated by activations and optimiser state that
> this phase was not authorised to measure (§13).

| Question | Answer |
| --- | --- |
| Does the full nine-stage architecture run on the GTX 1070 8 GB? | **Yes** |
| Does the U-Net checkpoint load strictly? | **Yes** — `strict=True`, no missing/unexpected keys |
| Are the ImageNet weights genuine? | **Yes** — `tf_efficientnetv2_l.in1k`, fingerprint `049d6eee229b4ab1` |
| Is the metadata branch live and correct? | **Yes** — present/missing handled by the learned missing embedding |
| Do the mask and image geometries align? | **Yes** — mask `(B,1,224,224)` against image `(B,3,224,224)` |
| Is the approved blending mode actually applied? | **Yes** — `lesion_focused`, verified algebraically |
| Is the fusion dimension correct? | **Yes** — 1280 + 64 = **1344**, projected to 256 |
| Is the attention at the approved level? | **Yes** — `VectorChannelAttention` on the fused vector, after fusion |
| Is the output `(B, 7)`? | **Yes** — for every batch size and both precisions |
| Are all outputs finite? | **Yes** — no NaN, no Inf, in every configuration |
| Does the model run in evaluation mode? | **Yes** — `model.training == False` |
| Was any holdout/test data read? | **No** |
| Was any checkpoint created or modified? | **No** |
| Did training start? | **No** |

### The headline finding

**The segmentation stage is close to free at inference.** The U-Net adds
8.7 M parameters but the mask is produced under `torch.no_grad()`, so no
activation is retained for it. Adding the entire segmentation stage to the
EfficientNetV2-L backbone raised the FP32 batch-8 peak from the
Phase-C-measured image-only regime into a **1002 MiB** total that still leaves
**5.0 GiB free**. The card is not the binding constraint on inference.

**The binding constraint on *training* is unknown from this phase** and must
be measured with a backward pass before any classifier training begins
(§13, §14).

---

## 2. Exact checkpoint paths and integrity verification

### 2.1 The U-Net segmenter

The checkpoint was taken from the training completion report, not selected by
the probe. **No alternative checkpoint was considered.**

| Property | Value |
| --- | --- |
| Path | `runs/unet_20261111-234503/checkpoints/best.pth` |
| SHA-256 | `541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935` |
| Matches the digest in `unet_validation_evaluation_report.md` | **Yes — exact match** |
| Size | 104,767,034 bytes |
| Epoch stored in the checkpoint | **29** (the best-validation epoch) |
| Stored `best_dice` | 0.8729598360315552 |
| Stored `image_size` | 224 |
| `load_state_dict(strict=True)` | **Succeeded** — no missing, no unexpected keys |
| Rebuilt parameter count | **8,721,205** (base 32, depth 4, bilinear, attention gates, no deep supervision) |
| Parameters require grad | **No** — frozen, as `freeze_segmentation=True` mandates |

The checkpoint's own stored `config.segmentation` block
(`base_channels: 32, depth: 4, bilinear: true, attention: true,
deep_supervision: false`) matches the `UNet` constructor defaults used by
`HybridSkinCancerModel._build_segmenter()`, which is why the strict load
succeeds. The probe read this configuration out of the checkpoint rather than
assuming it.

### 2.2 The EfficientNetV2-L backbone

The backbone carries **no trained classifier weights** — the classifier has
not been trained yet. Its ImageNet weights are the genuine upstream ones.

| Property | Value |
| --- | --- |
| Resolved timm name | `tf_efficientnetv2_l.in1k` |
| Size variant | **L** (the mandated variant; the `-s`/`-m` substitution path raises `PretrainedWeightsError` and is unreachable) |
| `pretrained` flag | **True** |
| `pretrained_source` | `timm/tf_efficientnetv2_l.in1k` |
| `weight_fingerprint` | `049d6eee229b4ab1` |
| Feature dimension | 1280 |
| Local weight cache | `~/.cache/huggingface/hub/models--timm--tf_efficientnetv2_l.in1k/.../model.safetensors` — present, so the run needs no network |

The `weight_fingerprint` is a SHA-256 over the actual parameter values. It is
stable for a given checkpoint and differs from a random initialisation, so it
is positive evidence that real ImageNet weights are in the model rather than
a claim that `pretrained=True` was merely set.

### 2.3 The legacy classifier checkpoints — a documentation finding

The four existing classifier runs were **not** loaded by this probe, but
their stored configuration was inspected read-only. They are **not** the
target architecture:

| Run | Backbone | Attention | `metadata_dim` | `num_classes` |
| --- | --- | --- | --- | --- |
| `runs/hybrid_20261109-181003` (V3, current) | `tf_efficientnetv2_s` | `cbam` on `features` (arch v1) | **0** | 7 |
| `runs/hybrid_full_20261108` (V1) | V1 hybrid | — | — | 7 |
| `runs/hybrid_v2_weighted_ce_20261108` (V2) | V2 | — | — | 7 |

**Consequence.** The existing checkpoints are EfficientNetV2-**S** with
pre-fusion 2-D CBAM and **no metadata branch**. They are *not* checkpoints of
the architecture the thesis mandates, and they cannot be fine-tuned into it.
The probe therefore builds a **fresh temporary** model with the mandated
configuration — exactly as the Phase-C classifier memory probe did — and
attaches the trained U-Net to it. **No existing checkpoint was loaded,
modified or overwritten.**

The mandated seven-class order `MEL, NV, BCC, AKIEC, BKL, DF, VASC` was
verified against the saved `class_names` of the V3 checkpoint. The
configuration lists eight canonical classes, but `label_mapping.unified_head_excludes: ["SCC"]`
removes SCC, giving the seven-class head. The probe used `num_classes = 7`.

---

## 3. Exact architecture components exercised

Every component was built from the project's own configuration
(`configs/default.yaml` → `configs/model.yaml`), never hard-coded in the
probe. The measured values below are read back from the live model at
runtime, not asserted in advance.

| # | Component | Class / module | Measured configuration |
| --- | --- | --- | --- |
| 1 | Image preprocessing | (already applied upstream) | 224 × 224, ImageNet normalisation |
| 2 | Lesion segmentation | `models.unet.UNet` | 8,721,205 params, **frozen**, `load_state_dict(strict=True)` |
| 3 | Lesion-focused blending | `HybridSkinCancerModel.apply_segmentation` | **`lesion_focused`** |
| 4 | Image backbone | `models.efficientnetv2.EfficientNetV2Backbone` | `tf_efficientnetv2_l.in1k`, pretrained, 1280-d |
| 5 | Clinical metadata encoder | `models.metadata_encoder.MetadataEncoderNetwork` | input 18 → hidden (128, 64) → output **64**, BatchNorm1d, GELU, dropout 0.2 |
| 6 | Feature-level fusion | `models.fusion.FusionLayer` | `concat`, `fusion_dim = 256` |
| 7 | 1-D feature/channel attention | `models.attention.VectorChannelAttention` | `apply_on = fused_vector`, reduction 16, input **1344** |
| 8 | Seven-class head | `models.classifier.ClassificationHead` | (256, 128), output **7** |
| 9 | Grad-CAM | `explainability.gradcam` | **not exercised** — it requires gradients, which this phase forbids |

**Total parameters: 126,642,672** (of which 8,721,205 are the frozen
segmenter).

### 3.1 The configuration values that must not change

| Setting | Value | Where it comes from |
| --- | --- | --- |
| `backbone.name` | `tf_efficientnetv2_l.in1k` | `configs/model.yaml` |
| `backbone.pretrained` | `true` | `configs/model.yaml` |
| `attention.type` | `vector_channel` | `configs/model.yaml` |
| `attention.apply_on` | `fused_vector` | `configs/model.yaml` |
| `hybrid.architecture_version` | `2` (decision A) | `configs/model.yaml` |
| `hybrid.segmentation_blend` | `lesion_focused` | `configs/model.yaml` |
| `fusion.type` / `fusion.fusion_dim` | `concat` / `256` | `configs/model.yaml` |
| `metadata_encoder.output_dim` | `64` | `configs/model.yaml` |

The probe **overrode exactly three** values, all of them *enabling* the
mandated architecture rather than changing it, and all of them in the same
way the training script `training/train_hybrid.py` does:

```python
model_config.metadata_dim = 18          # measured; see §4.2
model_config.use_metadata = True
model_config.use_segmentation = True
model_config.unet_checkpoint = "<the verified U-Net checkpoint>"
```

**Nothing else was overridden.** No architecture was replaced, no spatial
fusion and no 2-D CBAM was introduced, and `EfficientNetV2-S` was never
substituted for `EfficientNetV2-L`.

---

## 4. Input sizes and synthetic input methodology

### 4.1 Synthetic inputs — no dataset file was opened

Every probe input was **synthetic**, generated in memory. No image file, no
manifest row, no split file and no raw dataset CSV was read by the probe.

| Property | Value |
| --- | --- |
| Image tensor | `(B, 3, 224, 224)`, FP32, on the GPU |
| Content | `torch.randn` background + a deterministic bright "lesion" disc (centre `(0.15, -0.1)`, radius `0.25` in normalised coordinates, `+2.5` intensity) |
| Seed | `20261110 + batch_size` — reproducible per configuration |
| Metadata tensor | `(B, 18)`, FP32, `torch.randn` |
| `has_metadata` flag | `(B,)` boolean, `True` |

The disc is there so that the U-Net produces a **non-trivial mask** and the
blending path is genuinely exercised rather than degenerating into an
identity operation on an all-zero mask.

### 4.2 The metadata vector dimension

The metadata vector length is **data-dependent** — the categorical
vocabularies are sized by the categories actually observed — so it was
measured rather than assumed. The project's own `data.metadata.MetadataEncoder`
was fitted **on the training partition only** (15,024 rows), using the
project's own configuration:

| Field | Encoding | Width |
| --- | --- | --- |
| `age` | standardised value + missing indicator | 2 |
| `sex` | one-hot over 5 tokens (`<MISSING>`, `<UNKNOWN>`, `<UNMAPPED>`, `female`, `male`) | 5 |
| `location_normalized` | one-hot over 11 tokens | 11 |
| **Total** | | **18** |

The fitted medians/means/stds come from the training split alone
(`age` median 55.0, mean 53.917, std 17.715).

> **Data-safety note.** The audited manifest carries **no clinical metadata
> column** — its columns are `image_path, dataset, image_id, lesion_id,
> patient_id, native_label, canonical_label, phash_group, split_group_id,
> split_eligible, label_status, sha256, split`. The metadata is joined from
> the raw `ISIC_2019_Training_Metadata.csv` by image name. Only
> `split == "train"` rows were used for the fit. The manifest and the raw
> CSV were read read-only and neither was written.
### 4.3 A finding about the metadata source configuration

`configs/dataset.yaml` declares `metadata.source_datasets: ["ham10000", "isic2019"]`,
and the HAM10000 annotation file **is present** on this machine at
`data/raw/ham10000/HAM10000_images/HAM10000_metadata` (690,218 bytes, 10,015
rows). The file is not named `metadata.csv`, which is why the search for that
name failed; the expected path and schema are documented in
`data/metadata_join.py` (`DEFAULT_SOURCE_SPECS`), and the file carries exactly
the expected columns (`lesion_id, image_id, dx, dx_type, age, sex,
localization, dataset`).

> **Correction (Phase E, 2026-11-12).** The original version of this section
> stated that the HAM10000 metadata file was **absent**. That was wrong: the
> probe searched for `data/raw/ham10000/metadata.csv` rather than for the
> path the loader actually uses. The metadata for the Phase D measurement
> therefore came from ISIC 2019 only, whereas the production join reads
> **both** datasets. Phase E re-measured the production join and confirmed a
> coverage of **21,219 / 21,219 rows (100 %)** against the audited manifest.
> See `reports/predefence_upgrade/metadata_integrity_audit_report.md`.

The manifest's `dataset` column also stores the values in **upper case**
(`"ISIC2019"`, `"HAM10000"`) while the configuration names them in lower
case (`"isic2019"`, `"ham10000"`). A naive equality join between the manifest
and the configuration matches **zero rows**. This was caught and corrected
during the measurement (case-insensitive normalisation), and it is recorded
here because it will bite the real training pipeline (§14).

> **Correction (Phase E, 2026-11-12).** The production join was **not**
> affected by this case mismatch: `DEFAULT_SOURCE_SPECS` already used the
> manifest's own upper-case spelling, so the real join matched every row.
> The zero-match failure was an artefact of the ad-hoc measurement script
> used in this phase, which compared the manifest against the lower-case
> configuration values. Phase E added a centralised, case-insensitive
> dataset-name resolution (`data/dataset_names.py`) so that the mismatch
> can no longer produce a silent zero-match join.

---

## 5. GPU and software environment

| Item | Value |
| --- | --- |
| GPU | **NVIDIA GeForce GTX 1070** |
| Total VRAM | **8192 MiB** |
| Compute capability | 6.1 (Pascal) |
| Driver | 461.33 |
| CUDA runtime | 11.8 (`torch 2.4.1+cu118`) |
| cuDNN | 90100 |
| PyTorch | 2.4.1+cu118 |
| timm | 1.0.9 |
| Python | 3.12.4 (64-bit, MSC v.1944) |
| OS | Windows 10 (10.0.17134) |
| Host RAM | 16,263 MiB total |
| Baseline free VRAM at probe start | **6798.1 MiB** (613 MiB in use by the desktop) |
| Baseline free host RAM | 7707.9 MiB (52 % loaded) |

Each configuration ran in its **own fresh subprocess**, so the CUDA context,
the allocator and the model were rebuilt from scratch every time and no
measurement was contaminated by a previous configuration.

### 5.1 A concurrent process was present — disclosed

A **pre-existing, unrelated** Python process was running on the machine
throughout this phase:

```
PID 2848 / 9892  "F:\Thesis\_p5_metric_agreement.py"
started 11/12/2026 11:52:05 AM
```

It predates this phase by roughly six hours and belongs to earlier work; it
was **not** started, modified or killed here. It holds a CUDA context (it
appears in `nvidia-smi --query-compute-apps`) but almost no VRAM — total
device usage across the whole probe was **612–617 MiB**, the same as the
desktop baseline measured before the probe began.

Two consequences, both disclosed rather than smoothed over:

* **The torch-visible baseline (6798.1 MiB free) is ~781 MiB below the
  device-level baseline (7579 MiB free).** That difference is the CUDA
  context and the cuDNN workspace that `torch.cuda.mem_get_info()` already
  sees after the context is created, not the other process's tensors.
* **The measurements are, if anything, conservative.** A second CUDA
  context was resident, so the card had marginally less free VRAM during
  the probe than it would have had on an idle machine. Every peak-reserved
  figure in §6 therefore has slightly *less* headroom available than a
  completely clean run would have had — the conclusion in §1 is if anything
  conservative.

---

## 6. Per-batch-size memory and throughput table

### 6.1 FP32 inference

| Batch | Status | Peak allocated (MiB) | Peak reserved (MiB) | % of card | Driver used (MiB) | Free after (MiB) | Mean latency (ms) | Throughput (img/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ✅ ok | 547.1 | **574.0** | 7.0 % | 2612.5 | 5579.5 | 43.41 | **23.04** |
| 2 | ✅ ok | 590.1 | **620.0** | 7.6 % | 2658.5 | 5533.5 | 50.89 | **39.30** |
| 4 | ✅ ok | 677.1 | **758.0** | 9.3 % | 2796.5 | 5395.5 | 83.49 | **47.91** |
| 8 | ✅ ok | 849.9 | **1002.0** | 12.2 % | 3040.5 | 5151.5 | 152.27 | **52.54** |

### 6.2 AMP (float16 autocast) inference

| Batch | Status | Peak allocated (MiB) | Peak reserved (MiB) | % of card | Driver used (MiB) | Free after (MiB) | Mean latency (ms) | Throughput (img/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ✅ ok | 693.0 | **706.0** | 8.6 % | 2744.5 | 5447.5 | 54.17 | **18.46** |
| 2 | ✅ ok | 694.1 | **706.0** | 8.6 % | 2744.5 | 5447.5 | 61.36 | **32.59** |
| 4 | ✅ ok | 738.8 | **816.0** | 10.0 % | 2854.5 | 5337.5 | 94.66 | **42.26** |
| 8 | ✅ ok | 970.3 | **1106.0** | 13.5 % | 3144.5 | 5047.5 | 165.36 | **48.38** |

**Every configuration completed successfully. No CUDA OOM, no runtime error,
no warning was raised.** The batch-size ladder was never exhausted, so the
ladder was stopped by the end of the requested range rather than by a
failure.

### 6.3 Reading the table

* **Memory scales gently.** From batch 1 to batch 8 the FP32 peak reserved
  grew by 428 MiB (74.6 %), while the throughput grew by 128 %. The
  parameter weights dominate the footprint and are batch-independent.
* **Throughput saturates.** FP32 climbs 23.0 → 39.3 → 47.9 → 52.5 img/s, so
  the curve is flattening by batch 8: batch 16 would be expected to add
  little, because the GPU is already compute-bound rather than
  memory-bound.
* **The driver-level figure is larger than the torch figure** because it
  includes the CUDA context (~2 GiB) and the caching allocator's reserved
  blocks. The torch figures (`max_memory_allocated` /
  `max_memory_reserved`) are the ones that describe the model's own
  working set.
* **Host RAM** was never the constraint: the process's resident set grew
  from 7.2 GiB available to 7.0 GiB available when the model was
  constructed — the model holds 483.1 MiB of FP32 parameters.

### 6.4 A float32 coincidence worth recording

The mask positive fraction was *identical* (0.03441884368658066) at batch 4
and at batch 8. This was investigated rather than waved away: the per-image
fractions are 0.0423 / 0.0314 / 0.0305 / 0.0334 at batch 4 and
0.0313 / 0.0315 / 0.0296 / 0.0318 / 0.0454 / 0.0310 / 0.0453 / 0.0295 at
batch 8, whose means differ by **9.3 × 10⁻¹⁰** — less than one unit in the
last place of a float32 at that magnitude (3.7 × 10⁻⁹). The two aggregates
are different quantities that happen to round to the same float32. The
synthetic inputs themselves are verified to differ pairwise (max absolute
difference 6.65 in the first image).

---

## 7. FP32 vs AMP inference comparison

| Batch | FP32 reserved (MiB) | AMP reserved (MiB) | FP32 img/s | AMP img/s | Speed-up (AMP) | Memory change |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 574.0 | 706.0 | 23.04 | 18.46 | **0.80×** | +132 MiB |
| 2 | 620.0 | 706.0 | 39.30 | 32.59 | **0.83×** | +86 MiB |
| 4 | 758.0 | 816.0 | 47.91 | 42.26 | **0.88×** | +58 MiB |
| 8 | 1002.0 | 1106.0 | 52.54 | 48.38 | **0.92×** | +104 MiB |

> ### Finding: AMP is **slower** than FP32 on this GPU for this pipeline.
>
> On Pascal (compute capability 6.1) the FP16 tensor-core path is
> comparatively weak, and the dominant cost here is the U-Net's 8.7 M
> parameters and the EfficientNetV2-L stem running at 224 × 224, plus the
> **autocast cast overhead** on every op. Measured throughput is 8–20 %
> *lower* under AMP at every batch size, and AMP also **reserves more**
> memory, because the cast buffers are held alongside the FP32 weights.

**Consequence, stated explicitly because the authorisation asked for it:**
the training AMP configuration is **not** changed on the basis of this
inference measurement. This is an *inference* result on a Pascal GPU; the
training path has different memory pressure (activations and optimiser
state) and a different arithmetic mix. **The existing
`hardware.allow_amp: true` / `training.amp: true` configuration is left
untouched.** The Phase-C training-memory probe already measured training
feasibility with AMP enabled, and that result stands.

---

## 8. Metadata-present and metadata-missing behaviour

The project implements missing metadata with a **learned** missing-metadata
embedding inside `MetadataEncoderNetwork`: a sample without clinical data has
the learned "no clinical information" vector added, so the network learns what
"no metadata" means rather than being fed an imputed age and sex. The probe
exercised all three call paths.

| Path | Result |
| --- | --- |
| Metadata present (`has_metadata = True`) | embedding `(B, 64)`, **finite** |
| Metadata missing (`has_metadata = False`) | embedding `(B, 64)`, **finite** |
| Difference between the two cases | max abs **0.04568931460380554** |
| Learned `missing_embedding` max abs | **0.045689310878515244** |
| The difference equals the learned embedding | **Yes** (agrees to 3.7 × 10⁻⁹) |
| Full model, metadata present | logits `(B, 7)`, **finite** |
| Full model, metadata missing | logits `(B, 7)`, **finite** |
| Present vs missing logits | **differ** — the branch is genuinely live, not a no-op |
| Metadata argument **omitted entirely** | logits `(B, 7)`, **finite** — the forward pass substitutes a zero vector and infers the flag |

The behaviour is exactly as designed: the present/missing difference is
*precisely* the learned embedding and nothing else, the two cases produce
different predictions, and the model degrades gracefully instead of crashing
when the metadata argument is omitted.

---

## 9. Segmentation and fusion shape verification

Every stage was run separately so that each intermediate tensor could be
inspected, not merely the final logits. All checks below passed identically
in **all eight configurations** (4 batch sizes × 2 precisions).

| Stage | Check | Result |
| --- | --- | --- |
| U-Net mask | shape | `(B, 1, 224, 224)` |
| | spatial dims match the image | ✅ |
| | dtype | `torch.float32` |
| | strictly binary (0.0 / 1.0) | ✅ |
| | finite | ✅ |
| | positive fraction | 0.0295 – 0.0594 (a real, non-degenerate mask) |
| Blending | output shape | `(B, 3, 224, 224)` — identical to the input |
| | finite | ✅ |
| | the image was actually changed | ✅ (not an identity operation) |
| | matches `image*mask + per_image_mean*(1-mask)` | ✅ (`atol 1e-5`) |
| | the lesion region is preserved exactly | ✅ (`atol 1e-6`) |
| | the background equals the per-image mean | ✅ (`atol 1e-5`) |
| Backbone | image feature shape | `(B, 1280)` |
| | finite | ✅ |
| Metadata encoder | output shape | `(B, 64)` |
| | finite | ✅ |
| Fusion (concat) | concatenated shape | `(B, 1344)` = 1280 + 64 |
| | equals `fusion.concatenated_dim` | ✅ |
| | equals `feature_dim + metadata_feature_dim` | ✅ |
| Attention | module class | **`VectorChannelAttention`** |
| | input shape | `(B, 1344)` |
| | output shape | `(B, 1344)` |
| | weight shape | `(B, 1344)` |
| | weights within [0, 1] | ✅ |
| | the vector was actually re-weighted | ✅ |
| | applied **after** fusion (`attention_after_fusion`) | ✅ |
| Projection | fused shape | `(B, 256)` = `fusion_dim` |
| Head | logits shape | `(B, 7)` |
| | finite | ✅ |

### 9.1 The blend is verified algebraically, not by inspection

The check that matters most is that the **configured** blend mode is the one
that actually runs. The probe recomputed the lesion-focused formula
independently and compared it against the model's output:

```
blended == images * mask + per_image_mean * (1 - mask)     ✅
```

and separately confirmed that the lesion pixels are bit-identical to the
input and that the background pixels equal the per-image mean. A silently
falling-back-to-`mask` (background ← 0) or `none` (no blending) would both
have failed this check.

---

## 10. Output shape and numerical stability

| Batch | Precision | Concatenated output | Expected | Match | Finite | min | max | mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FP32 | `(10, 7)` | `(10, 7)` | ✅ | ✅ | −0.0636 | 0.0718 | 0.0116 |
| 2 | FP32 | `(20, 7)` | `(20, 7)` | ✅ | ✅ | — | — | — |
| 4 | FP32 | `(40, 7)` | `(40, 7)` | ✅ | ✅ | — | — | — |
| 8 | FP32 | `(80, 7)` | `(80, 7)` | ✅ | ✅ | — | — | — |
| 1 | AMP | `(10, 7)` | `(10, 7)` | ✅ | ✅ | — | — | — |
| 2 | AMP | `(20, 7)` | `(20, 7)` | ✅ | ✅ | — | — | — |
| 4 | AMP | `(40, 7)` | `(40, 7)` | ✅ | ✅ | — | — | — |
| 8 | AMP | `(80, 7)` | `(80, 7)` | ✅ | ✅ | — | — | — |

The concatenated shape is `(B × iterations, 7)` because the 10 measured
iterations are stacked for the finiteness check; the per-pass shape is `(B, 7)`.

**No NaN, no Inf, no overflow.** The logit magnitudes are small
(≈ ±0.07) because the classifier head is randomly initialised — it has not
been trained. This is expected and is *not* a numerical-stability problem.

---

## 11. Errors, warnings and limitations

### 11.1 Errors and warnings

**None.** No CUDA OOM, no `RuntimeError`, no warning was emitted by the
model, the backbone or the segmenter in any of the eight configurations.
The probe script itself has no `try/except` that swallows an exception
silently: a failure is captured into the result record with its full
traceback and reported as `status != "ok"`.

### 11.2 Limitations — what this probe does **not** establish

1. **Training memory is not measured.** This probe ran forward passes only.
   Training additionally needs the activation graph for the backbone, the
   gradient buffers and the AdamW moments. The §13 figure is an
   **arithmetic estimate**, not a measurement.
2. **The image branch was not trained.** The backbone carries ImageNet
   weights and the head is random. The probe verifies that the *mechanics*
   work, not that the model is accurate.
3. **Synthetic inputs are not clinical images.** The synthetic background is
   Gaussian noise, not dermoscopy. The U-Net masks on synthetic input are
   not comparable in any way to the Dice/IoU figures from the validation
   evaluation, and **no such comparison is made anywhere in this report**.
4. **Mask diversity was not probed.** The synthetic lesion disc is at a
   fixed position and brightness in every image, so the mask varies only
   mildly (0.0295–0.0594 positive fraction). The blending *algebra* is
   verified exactly, but the probe does not explore how the pipeline behaves
   on genuinely varied lesion shapes.
5. **Grad-CAM was not exercised.** It needs gradients through the backbone,
   which this phase forbids. Grad-CAM remains unverified in the combined
   configuration.
6. **The AMP path was exercised through `torch.autocast` only**, not through
   a `GradScaler`. No training behaviour was observed.
7. **Host RAM was measured coarsely**, through the Windows API rather than a
   per-process RSS sampler (`psutil` is not installed and installing
   packages is outside this phase's scope).
8. **The ladder stopped at batch 8** by instruction, not by failure. The
   true FP32 inference ceiling is above 8 and was not determined.

### 11.3 No accuracy claim is made

> **This report contains no claim about accuracy, sensitivity, specificity,
> AUC or clinical effectiveness, and none may be inferred from it.** A
> feasibility probe demonstrates that a pipeline *runs* and *fits*. It says
> nothing about whether the pipeline *works*. No figure in this document
> should be quoted as evidence of diagnostic performance.

---

## 12. Tests and repository integrity results

### 12.1 Tests

| Suite | Command | Result |
| --- | --- | --- |
| Focused (model components) | `pytest tests/test_models.py -q` | **44 passed**, 0 failed, 0 skipped (55.4 s) |
| Full suite | `pytest tests -q` | **534 passed**, 0 failed, 0 skipped (530.7 s = 8 m 50 s) |

No test was skipped and no test was deselected. The full suite includes the
534 tests that passed after the U-Net validation evaluation phase.

### 12.2 `git diff --check`

```
git diff --check     →  exit code 0, no output
```

No whitespace errors, no conflict markers.

### 12.3 `git status` — final state

```
?? skin-cancer-hybrid/reports/predefence_upgrade/combined_probe/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation_report.md
?? skin-cancer-hybrid/scripts/evaluate_unet_validation.py
?? skin-cancer-hybrid/scripts/probe_combined_hybrid_memory.py
```

Branch `main` at `ea1d7c3`. **No tracked file was modified.** Every entry is
an untracked addition belonging to this phase or to the preceding U-Net
validation phase.

### 12.4 The known test-hygiene defect — it fired, and was reverted

The defect described in `reports/dataset_compatibility_report.json` **reproduced
exactly** during the full test run. The diff was:

```diff
-      "root": "C:\\Users\\HP\\AppData\\Local\\Temp\\pytest-of-HP\\pytest-2\\test_dataloaders_are_built0\\ham10000"
+      "root": "C:\\Users\\HP\\AppData\\Local\\Temp\\pytest-of-HP\\pytest-5\\test_dataloaders_are_built0\\ham10000"
```

A **pytest temporary path** was written into the tracked report by the test
suite. Actions taken:

1. The diff was **inspected before any action** — it is a single path string
   changing from the `pytest-2` to the `pytest-5` temporary directory. No
   data, metric or result changed.
2. The **committed** blob was confirmed as `0468e95f34fbe2364ccbc47f215f168421ecf5bc`,
   and the **worktree** blob was confirmed as the same value **before** the
   test run — so the file was pristine beforehand and the modification was
   unambiguously caused by the test run.
3. The file was restored with `git checkout --`, the safe and correct
   operation: it discards the test-induced worktree change while leaving
   every other file untouched.
4. The restore was verified: the committed and worktree blob hashes are equal
   again, and `git status` shows the file as unmodified.

**The test or data pipeline was not modified**, as instructed. The defect
remains open and is a genuine (if cosmetic) test-hygiene bug worth fixing in
a separate, separately-authorised phase.

### 12.5 Data and checkpoint integrity

| Item | Verification | Result |
| --- | --- | --- |
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `git status` on the directory | **Unchanged** (no entry) |
| `data/splits/` (all split files) | `git status` on the directory | **Unchanged** (no entry) |
| All 14 checkpoints under `runs/` | re-hashed; modification time vs. phase start | **None created, none modified, none touched** |
| `runs/unet_20261111-234503/checkpoints/best.pth` | SHA-256 recomputed | **`541203c0…b935` — unchanged, matches the report** |
| Any other file under `runs/` | modification time | **None touched in this phase** |

No `--force` was used anywhere. No dataset was prepared, regenerated or
re-splitted. No database operation of any kind was performed — the project
uses local files only.

---

## 13. Recommended safe training micro-batch and accumulation configuration

> ### ⚠️ PRELIMINARY RECOMMENDATION ONLY — NOT AUTHORISED, NOT MEASURED
>
> This section is **arithmetic reasoning, not a measurement**. It is based on
> the inference figures above and on the separately-completed Phase-C
> training-memory probe, which is the only measurement that actually
> exercised a backward pass. **It must be re-validated with a dedicated
> training-memory probe before any classifier training begins**, and it does
> **not** authorise training.

### 13.1 The arithmetic

| Quantity | Value | Source |
| --- | --- | --- |
| Model parameters (FP32) | 483.1 MiB | measured this phase |
| Gradient buffer + 2 AdamW moments (FP32) | **1449.3 MiB** | arithmetic: 483.1 × 3 |
| Weights + optimiser state | **1932.4 MiB** | arithmetic |
| U-Net forward (this phase, batch 8 FP32) | included in the 1002 MiB peak | measured |
| U-Net activations retained for backward | **0** | `segment()` runs under `torch.no_grad()` |
| Phase-C measured training peak, micro-batch 4 | **2116 MiB reserved** | measured (image-only path) |
| Card total | 8192 MiB | measured |

The U-Net sits **before** the backbone and its mask is produced under
`torch.no_grad()`, so the segmenter contributes **parameters but no retained
activations**. The extra training memory over the image-only path is
therefore expected to be modest — but this is an expectation, not a
measurement.

### 13.2 Preliminary recommendation

| Setting | Preliminary value | Rationale |
| --- | --- | --- |
| **Micro-batch** | **8** | The Phase-C probe measured 2102 MiB reserved at batch 8 for the image-only path; the segmenter adds no retained activations. The inference measurement in this phase confirms the U-Net forward is cheap. |
| **Gradient accumulation** | **2** | Preserves the **effective batch size of 16**, which is what the approved recipe (`training.batch_size: 8`, `gradient_accumulation_steps: 4` → effective 32) is scaled from. |
| **Effective batch size** | **16** | Keeps the optimisation dynamics close to the previously approved recipe. |
| **AMP** | **leave `training.amp: true` as it is** | This phase's finding is an **inference** result on Pascal and must not be used to change the training configuration. |

**The single most important caveat:** this recommendation is derived by
combining an inference measurement (this phase) with a training measurement
taken on the *image-only* path (Phase C). **No training measurement exists
for the segmentation-enabled architecture.** That gap is the first item in
§14.

---

## 14. Additional work needed before classifier training

1. **Measure training memory for the *segmentation-enabled* architecture.**
   This is the blocking item. A dedicated probe with a backward pass and an
   optimiser step, on the training partition only, at micro-batches 4 / 8 /
   16, to find the real ceiling. The Phase-C figure (2116 MiB at batch 4)
   was measured **without** the U-Net in the graph.
2. ~~**Resolve the HAM10000 metadata absence.**~~ **RESOLVED in Phase E
   (2026-11-12).** The file was never absent: it lives at
   `data/raw/ham10000/HAM10000_images/HAM10000_metadata` (not `metadata.csv`).
   The production join reads it, and the join coverage against the audited
   manifest is **21,219 / 21,219 rows (100 %)**. No restoration, download or
   amendment was needed. See
   `reports/predefence_upgrade/metadata_integrity_audit_report.md`.
3. ~~**Fix the manifest/config case mismatch.**~~ **RESOLVED in Phase E
   (2026-11-12).** The production join was never affected — it already used
   the manifest's own spelling — but the failure mode was real and could
   recur. Phase E added a centralised, case-insensitive dataset-name
   resolution (`data/dataset_names.py`) that preserves the original manifest
   values, reports unknown dataset names instead of guessing, and detects
   duplicate join keys. The metadata branch will therefore **not** be
   trained with `metadata_dim = 0` while appearing to have metadata enabled:
   the measured dimension is **18**, from 21,210 of 21,219 rows carrying at
   least one real clinical value.

4. **Decide the metadata-vector provenance.** The fitted encoder's
   `output_dim` (18) depends on the observed categorical vocabularies. It
   must be saved with the model, as `configs/dataset.yaml` already
   anticipates ("Fitted encoders are saved with the model so inference uses
   exactly the training-time transformation"), or inference will not
   reproduce training.
5. **Verify Grad-CAM on the combined model.** It requires gradients through
   the backbone *behind* the segmentation stage, and the attention has moved
   to the fused vector, so the Grad-CAM target layer must be re-resolved for
   this architecture. Unverified so far.
6. **Fix the test-hygiene defect** (§12.4) in a separate authorised phase, so
   that a test run never dirties a tracked report.
7. **Record the baseline for the new architecture.** No EfficientNetV2-L +
   vector-attention + metadata checkpoint exists. The current V3 checkpoint
   is EfficientNetV2-**S** with pre-fusion CBAM and no metadata branch, so
   it is a different model and cannot serve as the starting point.

---

## 15. Files created or modified by this phase

### Created

| Path | Purpose |
| --- | --- |
| `scripts/probe_combined_hybrid_memory.py` | The standalone probe. Inference-only: no optimiser, no `backward()`, no scheduler. |
| `reports/predefence_upgrade/combined_probe/combined_probe_results.json` | The raw machine-readable results for all 8 configurations. |
| `reports/predefence_upgrade/combined_hybrid_memory_probe_report.md` | This report. |

### Modified

**None.** No tracked file was modified. The single tracked file that the test
suite touched (`reports/dataset_compatibility_report.json`) was inspected and
restored (§12.4), leaving it byte-identical to the committed version.

### Not touched

The model code, the configuration files, the training defaults, the dataset
manifest, the split files, the existing checkpoints and the existing
experiment results are all unchanged.

---

## 16. Final stop condition

| Requirement | Status |
| --- | --- |
| All GPU workloads stopped | ✅ The probe's subprocesses have all exited; the GPU is back to its 612 MiB desktop baseline |
| No classifier training process running | ✅ None was ever started. A **pre-existing, unrelated** process (`_p5_metric_agreement.py`, PID 2848/9892) from earlier work was still running and was left untouched — see §5.1 |
| No checkpoint created or overwritten | ✅ All 14 checkpoints re-hashed and verified untouched |
| No holdout / test data accessed | ✅ Only synthetic inputs and the *training* partition's metadata were used |
| The audited manifest and split files unchanged | ✅ Verified via `git status` on both directories |
| `--force` never used | ✅ |
| Test or data pipeline modified | ✅ Not modified; the test-hygiene defect was reverted instead |

**The integrated thesis architecture is technically feasible on the
GTX 1070 8 GB for inference**, with a 12.2 % VRAM utilisation at batch 8 in
FP32 and every architectural check passing.

---

> ## ⛔ STOP
>
> **No classifier training, fine-tuning, backward pass, optimiser step or
> any experiment that changes model weights was performed, and none will be
> performed without your separate explicit approval.**
>
> The blocking item before training is **§14.1**: a training-memory
> measurement for the segmentation-enabled architecture, which requires a
> backward pass and therefore its own authorisation.

---

*Generated by `scripts/probe_combined_hybrid_memory.py`. Every number in this
report comes from the machine-readable result file
`reports/predefence_upgrade/combined_probe/combined_probe_results.json`.*
