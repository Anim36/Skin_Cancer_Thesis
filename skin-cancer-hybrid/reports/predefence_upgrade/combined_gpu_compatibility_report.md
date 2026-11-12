# Combined U-Net + EfficientNetV2-L GPU Compatibility Audit

**Scope:** compatibility verification only — no training.
**Date of measurement:** 2026-11-10 (Windows local run).
**Repository:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Branch:** `main` (HEAD `42a92fb3f5dc`, tracking `origin/main`).

> **Training approval was NOT granted and was NOT assumed.**
> No training loop was started, no backward pass was executed, no optimiser was
> constructed, no checkpoint was created or modified, and nothing was committed
> or pushed. See [§10 Final safety verification](#10-final-safety-verification).

---

## 1. Environment summary

| Item | Measured value |
| --- | --- |
| GPU | NVIDIA GeForce GTX 1070 |
| Total VRAM | 8192 MiB (8.00 GiB), 15 SMs |
| Compute capability | 6.1 (Pascal) — **no native fp16 tensor-core path** |
| Driver | 461.33 (CUDA 11.2 driver-level capability) |
| OS | Windows 10 Enterprise 1803 (build 17134) |
| Python | 3.12.4 (MSC v.1944 64-bit) |
| PyTorch | 2.4.1+cu118 |
| cuDNN | 90100 (9.1.0) |
| timm | 1.0.9 |
| NumPy | 1.26.4 |
| `torch.cuda.is_available()` | `True` |
| Device count | 1 |

**AMP capability note.** The GTX 1070 is compute capability 6.1. PyTorch
reports `amp_hardware_supported = False` for this device: `torch.amp.autocast`
with `float16` is *emulated* by cuDNN software kernels rather than executed on
fp16 tensor cores, and `bfloat16` requires capability ≥ 8.0. Both were probed
anyway and the results are reported verbatim in [§6](#6-fp32-versus-amp-results).

**Disk space (relevant to test execution).** The C: drive was at 10.78 GiB free
with 20.39 GiB held in pytest scratch directories. The first full test run
failed for that reason (§9.3). After removing only pytest's own transient
scratch directories, C: had 31.22 GiB free and the suite passed completely.

---

## 2. Model and checkpoint identities

### 2.1 The mandatory backbone is genuinely EfficientNetV2-L

| Check | Result |
| --- | --- |
| `models.efficientnetv2.DEFAULT_BACKBONE_NAME` | `tf_efficientnetv2_l.in1k` |
| `configs/model.yaml` → `backbone.name` | `tf_efficientnetv2_l.in1k` |
| `configs/default.yaml` (merged) → `backbone.name` | `tf_efficientnetv2_l.in1k` |
| `HybridModelConfig.from_config({})` → `backbone_name` | `tf_efficientnetv2_l.in1k` |
| `HybridModelConfig.from_config(default.yaml)` → `backbone_name` | `tf_efficientnetv2_l.in1k` |
| **Resolved model name at runtime** | **`tf_efficientnetv2_l.in1k`** |
| `feature_dim` (read dynamically from `model.num_features`) | **1280** |
| Backbone parameter count | 117,234,272 |
| `pretrained_source` | `timm/tf_efficientnetv2_l.in1k` (local HF cache, no download) |

`from_config({})` — an empty configuration — resolves to the `-L` identifier and
**cannot** silently select EfficientNetV2-S. This confirms review finding B3
holds for the live configuration path, not just for the dataclass default.

### 2.2 Backbone resolution is strict about the size variant

Every `-L`-flavoured spelling resolves to the mandated checkpoint:

| Requested name | Resolved | Is `-L` | `feature_dim` |
| --- | --- | :---: | ---: |
| `efficientnetv2_l` | `tf_efficientnetv2_l.in1k` | yes | 1280 |
| `tf_efficientnetv2_l.in1k` | `tf_efficientnetv2_l.in1k` | yes | 1280 |
| `tf_efficientnetv2_l` | `tf_efficientnetv2_l.in1k` | yes | 1280 |
| `efficientnetv2_l.in1k` | `tf_efficientnetv2_l.in1k` | yes | 1280 |
| `tf_efficientnetv2_s.in1k` | `tf_efficientnetv2_s.in1k` | **no** | 1280 |

The last row is the intended, honest behaviour: an **explicit** request for the
`-S` checkpoint is honoured, because the guard protects against a *silent*
substitution, not against a deliberate choice. What is guaranteed is that a
configuration naming `-L` can never resolve to `-S`.

### 2.3 The hybrid model as built for this audit

| Property | Value |
| --- | --- |
| `architecture_version` | 2 (decision A) |
| Attention | `vector_channel` @ `fused_vector` (1-D channel attention after concatenation) |
| Fusion | `concat`, `fusion_dim` 256 |
| Image feature dim | 1280 |
| Metadata dim | 18 (fitted encoder) → 64-dim embedding |
| Concatenated vector | 1344 |
| Hybrid parameter count | 117,921,467 |
| U-Net parameter count | 8,721,205 (`base_channels=32`, `depth=4`) |
| Input | `(N, 3, 224, 224)` RGB, `preprocessing.image_size = 224` |

The metadata dimension of **18** was derived by fitting the real
`MetadataEncoder` against the audited manifest joined with the HAM10000 and
ISIC2019 annotations — 21,219 rows matched, 21,096 with age, 21,096 with sex,
19,670 with a usable normalised location.

---

## 3. Checkpoint-loading results

### 3.1 The 12 existing checkpoints — all load with `strict=True`

| Checkpoint | Loaded | `strict=True` | Class order | Rebuilt backbone |
| --- | :---: | :---: | :---: | --- |
| `_aborted_randominit_baseline_2026-11-06/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `_aborted_randominit_baseline_2026-11-06/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `baseline_smoke_20261107/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `baseline_smoke_20261107/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_20261109-181003/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_20261109-181003/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_full_20261108/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_full_20261108/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_smoke_20261108/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_smoke_20261108/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_v2_weighted_ce_20261108/best.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |
| `hybrid_v2_weighted_ce_20261108/last.pth` | yes | yes | canonical | `tf_efficientnetv2_s` |

**12 / 12 loaded with `strict=True`, 12 / 12 ran a forward pass, 12 / 12 carry
the canonical class order.**

### 3.2 ⚠️ Material discrepancy: every existing checkpoint is EfficientNetV2-**S**

This is the most important finding of the audit and it contradicts the framing
of the task brief.

**All 12 checkpoints were trained on `tf_efficientnetv2_s`, not on
`tf_efficientnetv2_l`.** Their stored `model_config.backbone_name` is
`"tf_efficientnetv2_s"` and their state dictionaries have the `-S` parameter
count:

| Checkpoint group | Stored backbone | Params in state dict |
| --- | --- | ---: |
| 4 × baseline (`kind: "baseline"`) | `tf_efficientnetv2_s` | 20,694,743 |
| 8 × hybrid (`attention_type: "cbam"`, `attention_apply_on: "features"`) | `tf_efficientnetv2_s` | 20,966,793 |

The mandated `-L` backbone has **117,234,272** parameters — roughly 5.6× larger.
Consequently:

* **No existing checkpoint can be loaded into the final EfficientNetV2-L
  architecture.** The tensors do not match, and `strict=True` correctly
  refuses them. The check in §3.1 therefore validates *legacy `-S` graph
  reconstruction*, which is exactly what the backward-compatibility requirement
  (Phase 6 item 15) asks for.
* The V1/V2/V3 checkpoints are also the **legacy attention graph**:
  `attention_type: "cbam"` with `attention_apply_on: "features"` (2-D CBAM on
  the backbone map, before the fusion) and no `architecture_version` field.
  The final architecture is version 2 (`vector_channel` @ `fused_vector`).
* **The EfficientNetV2-L classifier has no trained weights anywhere in the
  repository.** The `-L` backbone is ImageNet-pretrained (available in the local
  HF cache), but the classification head, the metadata encoder, the fusion
  projection and the vector attention are untrained. The final architecture
  therefore **must be trained from scratch on the backbone** — there is no
  checkpoint to evaluate.

This does not contradict the earlier implementation work: review finding B3
required that the *code* never silently fall back to `-S`, and that is verified
above. It does mean the `-L` configuration has never been trained, which is
consistent with training approval not having been granted.

### 3.3 The U-Net — no checkpoint exists

| Check | Result |
| --- | --- |
| Search patterns: `**/unet*.pth`, `**/*segmentation*.pth`, `**/checkpoints/unet*`, `**/*u_net*.pth`, `**/*unet*.pt` | **0 matches** |
| `configs/model.yaml` → `hybrid.unet_checkpoint` | `null` |
| `configs/model.yaml` → `hybrid.use_segmentation` | `false` |

There is **no trained U-Net checkpoint in the repository**. Consequences:

* The combined inference below attaches a **randomly initialised** U-Net. Its
  *shapes and memory footprint* are valid; its *segmentation output is
  meaningless* and no segmentation quality claim is made or should be made.
* The model's own guard behaves correctly. Building the hybrid with
  `use_segmentation=True` and no checkpoint raises:
  > `RuntimeError: use_segmentation=True requires a trained U-Net checkpoint
  > (hybrid.unet_checkpoint). Train one with python training/train_unet.py
  > first, or disable segmentation for a controlled ablation.`
* Per the task brief, this test was **not** replaced by training a U-Net. The
  U-Net-dependent parts of this audit are therefore *architectural
  compatibility only*.

---

## 4. Combined inference results

Method: `model.eval()` + `torch.inference_mode()`, `apply_segmentation=True`
(the real forward path `images → U-Net → mask → lesion-focused blend →
EfficientNetV2-L → fusion → vector attention → classifier`), with the U-Net
attached to `model.segmenter` so the production path is exercised end to end.

| Check | Batch 1 | Batch 2 | Batch 4 |
| --- | :---: | :---: | :---: |
| Output shape | `(1, 7)` | `(2, 7)` | `(4, 7)` |
| Output finite (fp32) | yes | yes | yes |
| NaN / Inf count | 0 / 0 | 0 / 0 | 0 / 0 |
| Softmax rows sum to 1 | yes | yes | yes |
| Repeatability (max abs diff over 2 runs) | 0.0 | 0.0 | 0.0 |
| `requires_grad` | `False` | `False` | `False` |
| `grad_fn` | `None` | `None` | `None` |
| Segmentation on ≠ off | yes | — | — |
| Parameter devices / dtypes | `cuda` / `float32` | same | same |

### 4.1 Mask and classifier-input compatibility

| Check | Result |
| --- | --- |
| U-Net input | `(N, 3, 224, 224)` |
| U-Net output | `(N, 1, 224, 224)` logits |
| Mask after sigmoid + threshold | `(N, 1, 224, 224)` binary float |
| Mask geometry vs classifier input | **identical (224×224)** |
| Interpolate path | bilinear `align_corners=False` when the mask size differs |
| Blended image shape | `(N, 3, 224, 224)` — unchanged by blending |

### 4.2 Lesion-focused blending correctness

| Check | Result |
| --- | --- |
| `lesion_focused` background == per-image mean | **verified numerically** (`allclose`, atol 1e-5) |
| `lesion_focused` changes the image | yes |
| Segmentation on vs off produces different logits | yes |

### 4.3 All four advertised blend modes

| Blend | Output shape | Finite | Equals input image | On ≠ off | Meaning |
| --- | --- | :---: | :---: | :---: | --- |
| `lesion_focused` | `(2, 3, 224, 224)` | yes | no | **yes** | lesion kept, background ← per-image mean |
| `mask` | `(2, 3, 224, 224)` | yes | no | **yes** | lesion kept, background ← 0 |
| `mean` | `(2, 3, 224, 224)` | yes | **yes** | no | ⚠️ **algebraically the identity** |
| `none` | `(2, 3, 224, 224)` | yes | **yes** | no | segmentation computed, not applied |

> ⚠️ **Finding — `segmentation_blend: "mean"` is a no-op.**
> The implementation is `images * mask + images * (1.0 - mask)`, which
> simplifies to `images` for every pixel. The mode is therefore
> indistinguishable from `none`, and the on/off comparison cannot distinguish
> "segmentation applied" from "segmentation not applied". This was
> independently confirmed at the algebraic level.
> The mode is *not* a defect in the sense of crashing — it constructs, runs and
> is finite — but its name implies a behaviour it does not have.
> **Recommendation:** either remove `mean` from the accepted set in
> `HybridModelConfig._validate_configuration()` and document the removal, or
> redefine it (e.g. blend the lesion with the mean of the *masked* region only).
> This audit did **not** change it, because the task brief forbids changing
> architecture or preprocessing configuration.

### 4.4 Metadata-present and metadata-absent paths

| Case | Shape | Finite | Notes |
| --- | --- | :---: | --- |
| all metadata present | `(2, 7)` | yes | explicit `has_metadata` flag = `True` |
| all metadata absent | `(2, 7)` | yes | flag = `False`, learned missing-embedding applied |
| mixed | `(2, 7)` | yes | per-sample flags honoured |

All three paths produce finite, seven-class output.

### 4.5 Class order

| Check | Result |
| --- | --- |
| Canonical order | `MEL, NV, BCC, AKIEC, BKL, DF, VASC` |
| `data.label_mapping.UNIFIED_CLASSES` | `MEL, NV, BCC, AKIEC, BKL, DF, VASC` — **matches** |
| Class names stored in all 12 checkpoints | identical to canonical — **matches** |
| Model `num_classes` | 7 |
| `softmax` over 7 logits | valid, rows sum to 1 |

---

## 5. GPU memory and stability measurements

All figures below are **PyTorch CUDA allocator** numbers (`torch.cuda.
memory_allocated` / `memory_reserved` / `max_memory_*`). They are reported
separately from the **driver-level** total reported by `nvidia-smi`, which
includes the CUDA context, other processes and the display driver.

`torch.cuda.reset_peak_memory_stats()` was called before every measurement and
`torch.cuda.synchronize()` after every timed region.

### 5.1 Staged VRAM

| Stage | Torch allocated | Torch reserved | `nvidia-smi` used | `nvidia-smi` total |
| --- | ---: | ---: | ---: | ---: |
| Before any model is loaded | 0.00 MiB | 0.00 MiB | 583 MiB | 8192 MiB |
| After U-Net **and** EfficientNetV2-L are loaded | 496.17 MiB | 508.00 MiB | 1170 MiB | 8192 MiB |
| After all inference (final) | 508.23 MiB | 726.00 MiB | 2049 MiB | 8192 MiB |

The gap between 496 MiB (PyTorch allocated) and 1170 MiB (`nvidia-smi` used) is
the CUDA context plus the desktop compositor and other applications — not model
memory.

### 5.2 Batch-size memory table (combined U-Net + EfficientNetV2-L)

**FP32**

| Batch | Peak allocated | Peak reserved | Latency / batch | Latency / image |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 547.08 MiB | 572.00 MiB | 49.43 ms | 49.43 ms |
| 2 | 590.46 MiB | 640.00 MiB | 50.52 ms | 25.26 ms |
| 4 | **677.13 MiB** | **764.00 MiB** | 83.15 ms | 20.79 ms |

**AMP (float16 autocast)**

| Batch | Peak allocated | Peak reserved | Latency / batch | Latency / image |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 765.99 MiB | 790.00 MiB | 49.43 ms | 49.43 ms |
| 2 | 826.96 MiB | 896.00 MiB | 57.45 ms | 28.72 ms |
| 4 | **942.95 MiB** | **1030.00 MiB** | 90.29 ms | 22.57 ms |

**Headroom at batch 4:** FP32 peak reserved 764 MiB of 8192 MiB (9.3 %);
AMP peak reserved 1030 MiB of 8192 MiB (12.6 %).

### 5.3 Stability

| Question | Answer |
| --- | --- |
| CUDA out-of-memory occurred? | **No** — at batch 1, 2 and 4, in both precisions |
| Outputs contain NaN or Inf? | **No** — 0 NaN, 0 Inf in fp32 and in AMP |
| FP32 outputs numerically finite? | **Yes**, all batch sizes |
| AMP outputs numerically finite? | **Yes**, all batch sizes (with the pretrained backbone — see §6.1) |
| Inference repeatable? | **Yes** — max abs difference 0.0 at every batch size |
| Gradient tracking accidentally left on? | **No** — `requires_grad=False`, `grad_fn=None` throughout |
| CUDA synchronisation / error handling | `torch.cuda.synchronize()` after every timed region; no CUDA errors raised |

---

## 6. FP32 versus AMP results

| Batch | FP32 finite | AMP finite | AMP dtype | Max abs diff (AMP vs FP32) | FP32 latency/img | AMP latency/img |
| ---: | :---: | :---: | --- | ---: | ---: | ---: |
| 1 | yes | yes | `float16` | 6.04 × 10⁻⁵ | 49.43 ms | 49.43 ms |
| 2 | yes | yes | `float16` | 3.90 × 10⁻⁵ | 25.26 ms | 28.72 ms |
| 4 | yes | yes | `float16` | 5.12 × 10⁻⁵ | 20.79 ms | 22.57 ms |

The AMP deviation from FP32 is of order 10⁻⁵ on logits whose magnitude is
~0.064 — i.e. well below the fp16 resolution limit for that scale, and
consistent with the 1e-4 tolerance used elsewhere in the project.

`bfloat16` autocast also ran successfully and produced finite output
(`torch.bfloat16`), although the hardware does not natively support it.

### 6.1 ⚠️ AMP is only safe with the *pretrained* backbone

A first pass of this audit used a **randomly initialised** backbone and
produced **all-NaN AMP logits at every batch size**, while FP32 stayed finite.
A stage-by-stage trace located the cause precisely:

| Stage | Random init | Pretrained (`tf_efficientnetv2_l.in1k`) |
| --- | ---: | ---: |
| 1 blended image | finite | finite |
| 2 image features (backbone output) | **all NaN (1280/1280)** | finite |
| 3 metadata features | finite | finite |
| 4 concatenated | NaN | finite |
| 5 attended | NaN | finite |
| 6 fused | NaN | finite |
| 7 logits | NaN | finite |

In fp32 the random-init backbone produced activations with an absolute maximum
of **1.49 × 10¹⁰**, which is far outside the fp16 range (65,504) and overflows
under autocast. The overflow occurs **inside the backbone**, before the
attention or fusion are reached.

**Practical consequence.** AMP inference on this architecture is safe **only
when the backbone carries the ImageNet weights**. Any run that initialises the
backbone from scratch must use fp32, or must handle the overflow explicitly.
Because the final architecture has no trained checkpoint (§3.2) but *does* use
the ImageNet-pretrained backbone, the measured AMP numbers above are the ones
that apply to the actual planned run.

---

## 7. CUDA errors or warnings

| Item | Status |
| --- | --- |
| CUDA errors raised | **none** |
| CUDA out-of-memory | **none** |
| `nvidia-smi` driver mismatch | none reported by the CUDA runtime |
| `torch.cuda.amp.autocast` deprecation | The **deprecated** `torch.cuda.amp.autocast(...)` spelling emits a `FutureWarning` in torch 2.4.1. The audit used `torch.amp.autocast("cuda", ...)`, which is the supported spelling. This is a **code-style note for `training/trainer.py`**, not a functional defect. |
| `torch.cuda.amp.GradScaler` on CC 6.1 | Not exercised — no backward pass was performed (see §10). |
| The U-Net `AttentionGate` uses `nn.BatchNorm2d` | Runs in `eval()` mode for inference, so no batch-statistics update occurs. Note for a future training run: `BatchNorm2d` in the U-Net attention gates sees a batch of 1 at inference. |

---

## 8. Missing dependencies or unverified components

| Component | Status | Impact |
| --- | --- | --- |
| **Trained U-Net checkpoint** | **MISSING** — none exists in the repository | The combined path was exercised with a randomly initialised U-Net. Shapes, memory and numerical behaviour are valid; **no segmentation quality claim is possible.** |
| **Trained EfficientNetV2-L classifier** | **MISSING** — all 12 checkpoints are `-S` | The final architecture cannot be evaluated; it can only be trained. |
| **Segmentation quality (Dice / IoU)** | **NOT VERIFIED, and not verifiable** | The audited classification manifest has no ground-truth segmentation masks. ISIC2018 Task 1 has 2,594 real masks but contributes **zero** rows to the audited manifest. No Dice/IoU is reported for classification images. |
| **Training memory** | **NOT MEASURED** | See §11. |
| **`nvidia-smi` vs PyTorch memory** | Both measured, reported separately | §5.1 |
| Network access | Not required | The `-L` ImageNet weights were already in the local HuggingFace cache (`models--timm--tf_efficientnetv2_l.in1k`). **Nothing was downloaded.** |

---

## 9. Test results

### 9.1 Final state — full suite

```
496 passed in 539.28s (0:08:59)
```

**496 passed, 0 failed, 0 errors, 0 skipped.**

### 9.2 Re-run of the previously failing files

After the disk issue was resolved, the eight affected test files were re-run in
isolation:

```
114 passed in 159.39s (0:02:39)
```

### 9.3 The first run failed for an environmental reason, not a code defect

The first full run reported `29 failed, 451 passed, 16 errors`. Every failure
was one of:

* `RuntimeError: [enforce fail at inline_container.cc:783] . PytorchStreamWriter failed writing file data.pkl: file write failed`
* `OSError: [Errno 28] No space left on device`
* `OSError: [WinError 112] There is not enough space on the disk`
* `OSError: could not create numbered dir with prefix test_...`

The C: drive had **10.78 GiB free** while pytest's own scratch directories held
**20.39 GiB**. The one failure with a different signature,
`test_near_duplicates_are_detected - assert 0 >= 1`, is the same root cause:
`cv2.imwrite` fails silently on a full disk, so the second image is never
written and there is nothing to deduplicate.

After removing **only** pytest's transient scratch directories (18.67 GiB from
the three newest runs, then 1.72 GiB, then 4.07 GiB from older runs), C: had
31.22 GiB free and **every one of those tests passed**. No test was modified,
weakened, skipped or deleted to obtain a passing result.

### 9.4 Network-dependent tests

None of the tests in this suite require network access. The ImageNet
EfficientNetV2-L weights used in this audit were read from the **local**
HuggingFace cache; no download was attempted and none was needed.

---

## 10. Final safety verification

| Item | Status |
| --- | --- |
| Training started | **No.** No `train_unet.py`, `train_hybrid.py`, `train_baseline.py`, `ablation_study.py` or `hyperparameter_search.py` invocation. |
| Optimizer step executed | **No.** No optimizer was ever constructed. |
| Backward pass executed | **No.** `loss.backward()` was never called. Every forward ran under `torch.inference_mode()`. |
| Gradient tracking | **Off.** `requires_grad=False`, `grad_fn=None` verified on every output. |
| Checkpoints created or modified | **No.** Verified by SHA-256 against the Phase 1 baseline: **12 / 12 unchanged**, 0 new, 0 removed. |
| Audited manifest modified | **No.** SHA-256 `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` — matches the expected original. |
| Internal holdout modified | **No.** All three artifacts byte-identical to baseline. |
| Holdout inspected or tuned against | **No.** The holdout was hashed only; it was never loaded, evaluated or used for any decision. |
| Model architecture changed | **No.** |
| Preprocessing configuration changed | **No.** |
| Packages installed / upgraded / downgraded | **No.** |
| `.env` / `.env.local` modified or printed | **No.** |
| Git commit / push / stash / reset / checkout | **No.** |
| Development server started | **No.** |
| Files deleted outside the repository | **No.** Only pytest's own transient scratch directories under `%TEMP%\pytest-of-HP` were removed, to free space for the test run. |

### 10.1 Git state — exactly which files changed

`git status --short --branch` is **identical to the Phase 1 baseline**. The
working tree carries only the changes made in the earlier implementation phase;
this audit added no tracked-file modifications.

```
 M skin-cancer-hybrid/configs/dataset.yaml
 M skin-cancer-hybrid/configs/model.yaml
 M skin-cancer-hybrid/configs/training.yaml
 M skin-cancer-hybrid/data/datasets.py
 M skin-cancer-hybrid/data/metadata.py
 M skin-cancer-hybrid/data/pipeline.py
 M skin-cancer-hybrid/models/attention.py
 M skin-cancer-hybrid/models/efficientnetv2.py
 M skin-cancer-hybrid/models/fusion.py
 M skin-cancer-hybrid/models/hybrid_model.py
 M skin-cancer-hybrid/models/metadata_encoder.py
 M skin-cancer-hybrid/tests/test_audited_manifest.py
 M skin-cancer-hybrid/training/train_hybrid.py
 M skin-cancer-hybrid/training/trainer.py
?? skin-cancer-hybrid/configs/dataset_legacy_v1.yaml
?? skin-cancer-hybrid/configs/dataset_v3.yaml
?? skin-cancer-hybrid/configs/default_legacy_v1.yaml
?? skin-cancer-hybrid/configs/default_v3.yaml
?? skin-cancer-hybrid/data/location.py
?? skin-cancer-hybrid/data/metadata_join.py
?? skin-cancer-hybrid/data/splits/
?? skin-cancer-hybrid/reports/final_hybrid_test_20261108/
?? skin-cancer-hybrid/reports/predefence_upgrade/
?? skin-cancer-hybrid/reports/v1_validation_20261109/
?? skin-cancer-hybrid/reports/v2_weighted_ce_validation_20261109/
?? skin-cancer-hybrid/scripts/create_internal_holdout.py
?? skin-cancer-hybrid/scripts/generate_gradcam_examples.py
?? skin-cancer-hybrid/scripts/verify_audit_integrity.py
?? skin-cancer-hybrid/tests/test_checkpoint_compatibility.py
?? skin-cancer-hybrid/tests/test_final_architecture.py
?? skin-cancer-hybrid/tests/test_gradient_accumulation.py
?? skin-cancer-hybrid/tests/test_predefence_architecture.py
?? skin-cancer-hybrid/tests/test_review_findings.py
```

`git diff --check` → **exit 0** (no whitespace errors; only the pre-existing
LF→CRLF notices, which are warnings, not errors).

### 10.1.1 One tracked file moved *back* to its committed state

`git status` before the audit listed
`M skin-cancer-hybrid/reports/dataset_compatibility_report.json`; after the
test suite it is **no longer listed as modified**. The test run regenerated the
file and it now matches HEAD exactly. The pre-existing modification was a
**pytest temp path that had leaked into the report**, not a substantive content
change — so the file is now *closer* to its committed state than before the
audit. `git diff --stat` on that path is empty.

Net effect: the audit left the tracked-file set one item **cleaner** than it
found it, and introduced no new tracked-file modification.

### 10.2 Files created by this audit

Inside the repository:

| File | Purpose |
| --- | --- |
| `reports/predefence_upgrade/combined_gpu_compatibility_report.md` | this report |
| `reports/predefence_upgrade/combined_gpu_compatibility_measurements.json` | raw measurements from the first audit pass |

Outside the repository (`F:\Thesis\`), all scratch/probe files: `_gpu_*.py`,
`_gpu_*.log`, `_gpu_*.json`, `_gpu_*.txt`, `_pytest_*.txt`, `_disk_report2.*`,
`_alive_test.py`, `_alive_check.txt`, `_shell_probe.txt`. These are outside the
repository and do not affect the thesis artifact set.

### 10.3 Artifact digests

| Artifact | SHA-256 | Status |
| --- | --- | --- |
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | **matches the expected original** |
| `data/splits/internal_holdout_v1.csv` | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` | unchanged |
| `data/splits/internal_holdout_v1.provenance.json` | `c927355e1c2c19a670d8c98e5535a48d65cb9cc4b78ac1c7005cc5453e636ee4` | unchanged |
| `data/splits/internal_holdout_v1.README.md` | `075de79f67565be8a322433dbe2d528bbf291facc9dd803473480ca357208cc1` | unchanged |
| 12 checkpoints under `runs/` | see §3.1 | **12 / 12 unchanged** |

---

## 11. Assessment: is batch size 4 inference feasible? Is the training configuration likely to fit?

### 11.1 Batch size 4 inference — **yes, comfortably**

Combined U-Net + EfficientNetV2-L at batch 4:

| Precision | Peak reserved | % of 8192 MiB | Verdict |
| --- | ---: | ---: | :---: |
| FP32 | 764.00 MiB | 9.3 % | **feasible** |
| AMP fp16 | 1030.00 MiB | 12.6 % | **feasible** |

No out-of-memory occurred, outputs are finite, and results are exactly
repeatable. Batch 4 inference is not merely feasible; it uses under one eighth
of the card.

### 11.2 The proposed training configuration — **qualified, not confirmed**

Proposed: `training.batch_size = 4` with `gradient_accumulation_steps = 4`
(effective batch 16), per `configs/training.yaml`.

**What the inference measurements do and do not establish.**

*They do establish* that the **forward graph** of the final architecture,
including the U-Net stage, fits in 8 GB at batch 4 with roughly 7.0–7.3 GiB of
headroom, and that the model is numerically stable in that configuration.

*They do not establish* that training fits, because training adds state that
inference does not have:

1. **Activations for the backward pass.** Inference frees each activation as
   soon as it is consumed; training retains them. The retained-activation
   footprint for EfficientNetV2-L at batch 4 is the dominant unknown.
2. **Gradient buffers.** 117,234,272 backbone parameters → ~447 MiB in fp32
   gradients, plus optimiser state.
3. **Optimiser state.** AdamW keeps two moments per parameter: ~894 MiB in fp32.
4. **The U-Net's trainable parameters.** With `freeze_segmentation=True` the
   U-Net contributes no gradient or optimiser state, but a *fine-tuned* U-Net
   would add 8,721,205 parameters (≈33 MiB gradients + ≈67 MiB AdamW state).
5. **CUDA context and fragmentation.** ~587 MiB of driver-level overhead was
   observed before any model was loaded, plus allocator fragmentation.

**Evidence that is favourable but not decisive.** The earlier, separate
backbone-only probe in `reports/predefence_upgrade/gpu_compatibility.md`
measured a **forward+backward** peak of 1.407 GiB in fp32 and 1.790 GiB in AMP
at batch 4 with the pretrained backbone, and confirmed gradients were
available in both precisions. That probe was backbone-only and did **not**
include the U-Net stage, the metadata encoder, the fusion projection, the
vector attention or the classifier head. It also did not include optimiser
state. Adding a forward+backward probe is explicitly **out of scope** for this
task, because it would require executing a backward pass.

**Conclusion.**

> Batch size 4 inference is **confirmed feasible** on this GPU with measured
> headroom.
>
> The proposed training configuration of **batch size 4 × gradient accumulation
> 4** is **plausible and probably fits**, based on the measured inference
> headroom and the earlier backbone-only forward+backward measurement — but
> this is **an engineering judgement, not a verified fact**. Training
> feasibility is **NOT confirmed** by this report.
>
> To convert it into a confirmed fact, an explicitly authorised, separate
> training-memory test is required: one forward + backward + optimiser step at
> batch 4 with the pretrained backbone, the U-Net stage present and frozen, the
> metadata branch enabled, and AdamW state allocated, with the peak recorded.

### 11.3 Practical notes for the eventual training run

1. **The backbone must be the pretrained one.** A from-scratch backbone
   overflows under fp16 autocast (§6.1). The final architecture is configured
   with `backbone.pretrained: true`, so this is satisfied by default.
2. **A U-Net checkpoint must exist first** if the segmentation ablation is to be
   run. Without one, `hybrid.use_segmentation` must stay `false` and the model
   will refuse to build with segmentation enabled (§3.3).
3. **AMP on this card is emulated.** It works and is finite with the pretrained
   backbone, but it gave no speed-up at batch 1 and a *slow-down* at batches 2
   and 4 (49.43 → 57.45 → 90.29 ms per batch vs 49.43 → 50.52 → 83.15 ms).
   Given that it also uses ~35 % more peak memory on Pascal, **fp32 is the
   better default for this GPU** unless a measurement shows otherwise on the
   actual training graph.
4. **`segmentation_blend: "mean"` should be resolved** before it is used in an
   ablation, since it is an identity (§4.3).
5. **Free disk space on C:** at least 20 GiB should be kept available, because
   a full pytest run writes several GiB of scratch.

---

## 12. Conclusion

The final architecture — ImageNet-pretrained EfficientNetV2-L, a 1-D
vector/channel attention on the concatenated image+metadata vector, and a
seven-class classifier in the canonical `MEL, NV, BCC, AKIEC, BKL, DF, VASC`
order — **runs correctly on the GTX 1070** at batch sizes 1, 2 and 4, in FP32
and in AMP, with finite and exactly repeatable outputs and no CUDA errors.
Batch-size-4 inference peaks at 764 MiB (FP32) or 1030 MiB (AMP) of the
8192 MiB card.

Two findings materially affect what happens next and must not be lost:

1. **No trained U-Net checkpoint exists**, so the segmentation stage is
   architecture-only in this audit and cannot be trained or evaluated without
   a separate, explicit approval.
2. **All 12 existing checkpoints are EfficientNetV2-S**, so they validate
   legacy-graph backward compatibility but are *not* usable with the final
   EfficientNetV2-L architecture — which therefore has never been trained.

The full test suite passes (**496 passed, 0 failed**); the earlier failure
count was a disk-space artefact and was fully resolved without touching a
single test.

**No training was started. No checkpoint was created or modified. The audited
manifest, the internal holdout and all 12 checkpoints are byte-identical to
their pre-audit state. Nothing was committed or pushed.**

*Awaiting explicit, separate approval before any training begins.*
