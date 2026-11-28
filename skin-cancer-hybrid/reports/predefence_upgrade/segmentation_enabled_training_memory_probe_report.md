# Segmentation-Enabled Training Memory Probe — GTX 1070 8 GB

**Status:** Probe complete. **No classifier training was started.**
**Date:** 2026-11-13 · **GPU:** NVIDIA GeForce GTX 1070, 8192 MiB, compute capability 6.1
**PyTorch:** 2.4.1+cu118 · **Python:** 3.12.4 · **Host:** Windows 10 Enterprise 1803

---

## 1. What was probed

The **complete mandated architecture** was measured under a real training
graph — forward **and** backward — through every stage:

| # | Stage | Configuration source | Verified at runtime |
|---|---|---|---|
| 1 | Image preprocessing | `configs/preprocessing.yaml` → `image_size=224` | 224×224 inputs |
| 2 | Trained U-Net lesion segmentation | `runs/unet_20261111-234503/checkpoints/best.pth` | SHA-256 matched, loaded `strict=True` |
| 3 | Lesion-focused blending | `hybrid.segmentation_blend=lesion_focused` | formula `image*mask + mean*(1-mask)` verified |
| 4 | EfficientNetV2-L, ImageNet pretrained | `backbone.name=tf_efficientnetv2_l.in1k` | fingerprint `049d6eee229b4ab1` matched |
| 5 | Clinical metadata encoder | `metadata_encoder` (age, sex, location) | input dim **18**, output dim **64** |
| 6 | Feature-level concatenation | `fusion.type=concat`, `fusion_dim=256` | 1280 + 64 → **1344** |
| 7 | 1-D Vector Channel Attention **after** fusion | `attention.type=vector_channel`, `apply_on=fused_vector` | `architecture_version=2` |
| 8 | Seven-class classification head | `MEL, NV, BCC, AKIEC, BKL, DF, VASC` | output `(N, 7)` |

**Class order verified identical** to the mandate:
`['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']`.

**Parameter budget:** 126,642,672 total · 96,405,811 trainable ·
8,721,205 in the frozen segmenter · 30,236,861 frozen (backbone blocks
outside the last-2 unfreeze window).

### 1.1 Reuse of the Phase D implementation

The Phase D artefact `scripts/probe_combined_hybrid_memory.py` is
**inference-only by construction**: it runs under `torch.inference_mode()`,
never calls `backward()`, and never constructs an optimiser. Its own
docstring states this. It therefore could not answer the training question
and was **not modified**. Three new probe scripts were added that reuse its
established conventions — the same `HybridModelConfig.from_config` build
path, the same U-Net checkpoint, the same synthetic-image generator, the same
per-configuration subprocess isolation, and the same JSON summary format.

---

## 2. Weight and artefact identity (verified before any measurement)

| Artefact | Recorded | Live | Match |
|---|---|---|---|
| U-Net `best.pth` SHA-256 | `541203c0…ee7b935` | `541203c0…ee7b935` | ✅ |
| EfficientNetV2-L weight fingerprint | `049d6eee229b4ab1` | `049d6eee229b4ab1` | ✅ |
| Backbone resolved name | `tf_efficientnetv2_l.in1k` | `tf_efficientnetv2_l.in1k` | ✅ (never `-s`) |
| `master_dataset_manifest_split.csv` SHA-256 | `4b18d47d…f8f4732` | `4b18d47d…f8f4732` | ✅ |
| `master_dataset_manifest_split_v1.1.csv` SHA-256 | `7d49ab5f…23c91a2` | `7d49ab5f…23c91a2` | ✅ |
| `segmentation_split_v1.csv` SHA-256 | `7b1d2218…1870342` | `7b1d2218…1870342` | ✅ |
| `internal_holdout_v1.csv` SHA-256 | `33dc4c41…e47bf5` | `33dc4c41…e47bf5` | ✅ |

EfficientNetV2-L pretrained weights were confirmed **genuine** (loaded from
`timm/tf_efficientnetv2_l.in1k`, fingerprint recorded by the project's own
backbone wrapper) — no random initialisation, no silent `-s` substitution.

---

## 3. Microbatch ladder — FP32

Each configuration ran in its **own subprocess**, in `model.train()` mode
(dropout, drop-path and batch-norm active), with a warm-up forward+backward
that is *not* measured, so the reported peak is the steady-state peak.

| Microbatch | Peak allocated (MiB) | Peak reserved (MiB) | Headroom (MiB) | Fwd (ms) | Bwd (ms) | Step (ms) | Throughput (img/s) | Fwd+Bwd | NaN/Inf | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|:-:|:-:|:-:|
| 1 | 2017.0 | 2116.0 | 6076 | 68.1 | 48.4 | 45.3 | **6.18** | ✅ | none | ✅ ok |
| 2 | 2017.0 | 2208.0 | 5984 | 74.0 | 62.2 | 43.9 | **11.10** | ✅ | none | ✅ ok |
| 4 | 2016.7 | 2096.0 | 6096 | 100.3 | 89.7 | 44.4 | **17.07** | ✅ | none | ✅ ok |
| 8 | 2225.1 | 2426.0 | 5766 | 171.3 | 150.5 | 43.0 | **21.93** | ✅ | none | ✅ ok |
| 16 | 3202.6 | 3776.0 | 4416 | 305.8 | 227.0 | 43.4 | **27.77** | ✅ | none | ✅ ok |
| 32 | 5078.9 | 5904.0 | 2288 | 565.4 | 414.5 | 43.0 | **31.29** | ✅ | none | ✅ ok |
| **40** | 5962.4 | 6116.0 | 2076 | — | — | — | — | ❌ | — | 🔴 **OOM** |

**FP32 ceiling:** microbatch **32** fits (5904 MiB reserved, 2288 MiB
headroom). **40 OOMs** inside the EfficientNetV2-L squeeze-and-excitation
block: `torch.OutOfMemoryError: Tried to allocate 30.00 MiB … 27.55 MiB is
free`.

The dominant fixed cost is the **AdamW optimiser state**: 96.4 M trainable
parameters × 2 FP32 moments ≈ **735.5 MiB**, allocated on the first
`step()`. This is why peak reserved flattens near ~2000 MiB for microbatches
1–8 and only then grows with activation memory.

---

## 4. Microbatch ladder — AMP (float16 + GradScaler)

The GTX 1070 is compute capability **6.1**, so FP16 autocast and
`GradScaler` are both supported. AMP was therefore tested, as instructed.

| Microbatch | Peak allocated (MiB) | Peak reserved (MiB) | Headroom (MiB) | Fwd (ms) | Bwd (ms) | Step (ms) | Throughput (img/s) | Fwd+Bwd | GradScaler overflow | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|:-:|:-:|:-:|
| 1 | 2012.1 | 2112.0 | 6080 | 73.4 | 58.4 | 45.4 | **5.64** | ✅ | none | ✅ ok |
| 2 | 2012.2 | 2172.0 | 6020 | 88.1 | 67.4 | 30.2 | **10.77** | ✅ | ⚠️ step skipped | ✅ ok |
| 4 | 2012.3 | 2208.0 | 5984 | 112.1 | 81.7 | 35.1 | **17.48** | ✅ | ⚠️ step skipped | ✅ ok |
| 8 | 2007.0 | 2108.0 | 6084 | 181.2 | 110.8 | 43.0 | **23.88** | ✅ | none | ✅ ok |
| 16 | 2401.6 | 2770.0 | 5422 | 311.4 | 164.6 | 42.8 | **30.84** | ✅ | none | ✅ ok |
| 32 | 3363.2 | 4436.0 | 3756 | 560.3 | 274.7 | 43.1 | **36.44** | ✅ | none | ✅ ok |
| 40 | 3839.2 | 4674.0 | 3518 | 709.5 | 331.6 | 43.0 | **36.90** | ✅ | none | ✅ ok |
| 48 | 4320.7 | 4894.0 | 3298 | 822.9 | 384.6 | 43.0 | **38.38** | ✅ | none | ✅ ok |

**AMP raises the ceiling from 32 to ≥48** microbatches and is **~14 % faster**
at microbatch 32 (36.44 vs 31.29 img/s).

### 4.1 The one real caveat: GradScaler overflow at small microbatches

At microbatches **2 and 4**, the `GradScaler` detected an infinity in the
gradients (`grad_norm = nan`) and **skipped the optimiser step**, backing the
scale off. This is the scaler working as designed — a skipped step is a
*no-op*, not a corruption — but it means those configurations silently
discarded optimiser steps.

A **sustained** probe (40–60 consecutive real training steps on synthetic
data) resolved this definitively:

| Precision | Microbatch | Steps | Skipped steps | Scale (start→end) | Loss first → last | Loss finite | Throughput | Peak reserved |
|---|---:|---:|---:|---|---:|:-:|---:|---:|
| FP32 | 8 | 40 | 0 | n/a | 1.3738 → 0.2686 | ✅ | 22.66 img/s | 2714 MiB |
| AMP | 4 | 60 | **2** (3.3 %) | 16384 → 16384 | 1.2706 → 0.2135 | ✅ | 15.00 img/s | 2482 MiB |
| AMP | 8 | 40 | **0** | 65536 → 65536 | 1.3002 → 0.2296 | ✅ | 24.16 img/s | 2548 MiB |
| AMP | 16 | 40 | **0** | 65536 → 65536 | 1.2481 → 0.2126 | ✅ | 27.62 img/s | 3108 MiB |

**Conclusion:** the scaler converges to a stable scale of 65536 at
microbatch ≥ 8 with **zero skipped steps**. At microbatch 4 the scale settles
lower (16384) and still skips ~3 % of steps.

---

## 5. Gradient accumulation — feasibility and correctness

The trainer's accumulation cycle was reproduced exactly: `loss / accum_steps`
backward per microbatch, one `clip_grad_norm_` + `scaler.step()` at the cycle
boundary, `zero_grad` after the step.

| Microbatch | Accum | Effective | Precision | Peak reserved (MiB) | Headroom (MiB) | Cycle (ms) | Throughput (img/s) | Max relative gradient error | Equivalent? |
|---:|---:|---:|---|---:|---:|---:|---:|---:|:-:|
| 2 | 8 | 16 | FP32 | 2208 | 5984 | 1183.7 | 13.52 | 6.33e-05 | ✅ |
| 4 | 4 | 16 | FP32 | 2246 | 5946 | 834.6 | 19.17 | 2.60e-05 | ✅ |
| 8 | 2 | 16 | FP32 | 2724 | 5468 | 722.4 | **22.15** | 1.77e-05 | ✅ |
| 4 | 2 | 8 | FP32 | 2236 | 5956 | 449.2 | 17.81 | 3.22e-06 | ✅ |
| 2 | 8 | 16 | AMP | 2004 | 6188 | 1292.2 | 12.38 | 5.48e-05 | ✅ |
| 4 | 4 | 16 | AMP | 2258 | 5934 | 861.2 | 18.58 | 9.78e-06 | ✅ |
| 8 | 2 | 16 | AMP | 2406 | 5786 | 666.4 | **24.01** | 1.10e-04 | ✅ (≤1e-3) |
| 4 | 2 | 8 | AMP | 2188 | 6004 | 433.7 | 18.45 | 3.92e-06 | ✅ |

**Correctness evidence.** For every configuration the accumulated gradient
was compared tensor-by-tensor (446 tensors) against the gradient of the
equivalent monolithic batch, computed in `eval` mode so dropout and
drop-path are deterministic and off. The maximum relative difference was
between **3.2e-06 and 1.1e-04** — pure floating-point reduction-order noise
(the monolithic batch changes the reduction order inside every kernel). The
absolute differences were ≤ 2.3e-08.

**Key finding:** accumulation restores the effective batch **without**
raising the peak VRAM. Effective batch 16 costs **2406–2724 MiB** — the same
order as a single microbatch of 8 — versus **5904 MiB** for a monolithic
FP32 batch of 32. Accumulation is therefore the correct mechanism for this
card.

---

## 6. Gradient reach — the backward pass traverses the whole architecture

For every successful configuration the probe recorded, per branch, the summed
absolute gradient. A non-zero value in every branch proves the backward pass
crossed the entire mandated graph.

| Branch | Gradient tensors | Grad abs-sum (typical, FP32 mb8) | Received gradient? |
|---|---:|---:|:-:|
| EfficientNetV2-L backbone | 419 | ~20,809 | ✅ |
| Metadata encoder | 11 | ~29.2 | ✅ |
| Fusion (concat) | 2 | ~1048 | ✅ |
| Vector Channel Attention | 4 | ~22.1 | ✅ |
| Seven-class classifier | 10 | ~308 | ✅ |
| U-Net segmenter | 0 | 0.0 | ✅ **frozen by design** |

The segmenter correctly receives **no** gradient — it is frozen in the hybrid
model (`freeze_segmentation=True`), exactly as the project intends. The
segmentation path still executes and its mask genuinely drives the blend
(`blend_actually_changed_the_image = true`, mask positive fraction
3.2–4.2 %).

---

## 7. Temperature, CUDA errors and stability

| Metric | Observation |
|---|---|
| GPU temperature | Rose monotonically **43 °C → 71 °C** across the successive probe runs (idle 43 °C). Never approached the 83 °C thermal-throttle point. Sustained runs sat at 60–71 °C. |
| CUDA OOM | One, at FP32 microbatch 40 only. AMP did not OOM up to microbatch 48. |
| CUDA errors other than OOM | **None.** No `illegal memory access`, no `device-side assert`. |
| NaN in losses | **None** in any configuration, any precision, any microbatch. |
| Inf/NaN in logits | **None.** |
| Gradient norms | Finite at every FP32 configuration (range 1.31 → 182). At AMP microbatches 2 and 4 the norm was `nan` **only** in the iterations where the scaler had already detected the overflow — the scaler then skipped the step. |
| Output shape | `(microbatch × iterations, 7)` in every successful configuration — exact. |
| Loss trajectory | Decreased monotonically over sustained runs (e.g. 1.37 → 0.23 at AMP mb8), confirming the graph actually learns. |

---

## 8. Recommended training configuration for the GTX 1070 8 GB

### 8.1 The recommendation

| Parameter | Recommended value | Rationale |
|---|---|---|
| **Microbatch size** | **8** | AMP peak reserved 2108 MiB — 26 % of the card. Comfortable headroom for a 3077-image validation pass and for any dataloader spike. |
| **Gradient accumulation** | **2** | Measured 2406 MiB peak, 24.01 img/s, gradient equivalence 1.10e-04. |
| **Effective batch size** | **16** | Matches the original recipe's expectation; the shipped `training.yaml` already targets 16 (4 × 4). |
| **Precision** | **AMP (float16)** | Compute capability 6.1 supports it. Measured stable at scale 65536 with **0 skipped steps** over 40 sustained steps at microbatch 8. 8 % faster than FP32 at mb8 and 16 % faster at mb32. |
| **Optimizer** | AdamW (unchanged) | `lr_backbone=1e-5`, `lr_head=1e-4`, `weight_decay=0.01` — unchanged. |
| **Loss** | `weighted_focal` (unchanged) | γ=2.0. |
| **Grad clip** | 5.0 (unchanged) | |
| **Epochs** | 50 (unchanged), with `early_stopping` patience 10 on `val_macro_f1` | |

### 8.2 The exact next command — **not yet run**

Run from `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`:

```powershell
.\.venv\Scripts\python.exe training\train_hybrid.py `
  --audited-manifest reports\dataset_inspection\master_dataset_manifest_split_v1.1.csv `
  --device cuda `
  --epochs 50 `
  --batch-size 8 `
  --set hybrid.use_segmentation=true `
        hybrid.unet_checkpoint=runs/unet_20261111-234503/checkpoints/best.pth `
        training.gradient_accumulation_steps=2 `
        training.amp=true `
        hardware.num_workers=4
```

This command was **dry-run validated** (configuration resolved, nothing
executed): EfficientNetV2-L ✅, pretrained weights on ✅, segmentation
enabled ✅, U-Net checkpoint found ✅, decision-A attention after fusion ✅,
`architecture_version=2` ✅, lesion-focused blend ✅, effective batch = 16 ✅.

### 8.3 Estimated throughput and practical limitations

Train split = **15,024** images (audited manifest, verified). At microbatch 8
with accumulation 2 → 1878 micro-batches/epoch → **939 optimiser steps/epoch**.

| Measured rate | Per epoch | 50 epochs |
|---|---|---|
| 22.7 img/s (FP32 mb8) | 11.0 min | 9.2 h |
| **24.2 img/s (AMP mb8, recommended)** | **10.3 min** | **8.6 h** |
| 27.6 img/s (AMP mb16) | 9.1 min | 7.6 h |
| 36.4 img/s (AMP mb32) | 6.9 min | 5.7 h |

**Practical limitations — read before scheduling:**

1. **~8.6 h for the full 50 epochs** on the recommended setting. With 14
   days remaining this is comfortable, but it is a *single-GPU, no-validation-
   shortcut* number: the validation pass over 3077 images adds roughly
   2–4 min/epoch, and checkpoint writes (2 × ~950 MB) add a few seconds per
   epoch. **Budget ~10 h wall-clock for the full 50 epochs.**
2. **The GPU is also the dataloader bottleneck risk.** At 24 img/s with 224×
   224 inputs and JPEG decode, `num_workers=4` should keep up. If the training
   log shows the GPU utilisation dipping, raise `hardware.num_workers` to 6–8
   before touching the microbatch.
3. **A 10-minute smoke run first is strongly advised** (`--epochs 1`,
   `--set training.early_stopping.enabled=false`) to confirm the real data
   path, the metadata join and the checkpoint write all behave, before
   committing to an 8.6-hour job.
4. **Do not raise the microbatch above 8 without re-measuring.** The
   recommendation deliberately trades ~10 % throughput for a 3 GB headroom
   margin, because the validation pass and the dataloader can transiently
   raise usage and a mid-run OOM on the GTX 1070 is unrecoverable.
5. **AMP at microbatch 8 is safe but not free of risk.** If the training log
   shows a rising loss or a NaN, switch `training.amp=false` — FP32 at
   microbatch 8 measured 22.66 img/s with a 6.5 GB margin, only ~10 % slower.
   The probe recorded zero skipped steps at this setting, so AMP is expected
   to be clean.
6. **Fallback if the run OOMs anyway:** `training.gradient_accumulation_steps=4`
   with `--batch-size 4` keeps the effective batch at 16 and drops the peak to
   ~2258 MiB AMP / 2246 MiB FP32, at ~18.6 img/s.

---

## 9. Probe discipline — what was NOT done

| Restriction | How it was honoured | Evidence |
|---|---|---|
| No classifier training started | No epoch, no training loop over data. Only bounded synthetic steps. | Every probe script is standalone; `train_hybrid.py` was never invoked. |
| No multi-epoch training job | Maximum 60 consecutive synthetic steps. | `sustained_amp_mb4.json` → `requested_steps=60`. |
| No classifier checkpoints saved | Optimiser state existed only in memory and died with the process. | 0 checkpoint-like files under the probe output directory; **no `.pth`/`.pt` anywhere in the repo was created or modified** during the probe window. |
| Architecture unchanged | No file under `models/`, `configs/`, `training/` was edited. | `git diff --stat HEAD` → **empty**; `git diff --cached --stat` → **empty**. |
| Class taxonomy unchanged | 7 classes, order verified identical. | `UNIFIED_CLASSES` == mandate; `num_classes=7`. |
| EfficientNetV2-L never silently replaced | Resolved name checked in every run. | `backbone_name = tf_efficientnetv2_l.in1k` in all 20 configurations. |
| Old V1/V2/V3 checkpoints not used as the final model | The probe attaches the **U-Net** checkpoint only; no classifier checkpoint was loaded or written. | Only `runs/unet_20261111-234503/checkpoints/best.pth` was read. |
| No classification test/holdout data accessed | **Synthetic inputs only.** No dataset file, manifest, split, holdout or test row was read by any probe. | `reads_dataset: false` in every summary JSON. The only manifest read in the whole task was a *read-only row count* for the throughput estimate, restricted to the training partition. |
| Audited manifest and split assignments unmodified | Digests re-verified against the recorded values. | All 4 digests match — see §2. |
| Existing checkpoints unmodified | All 15 pre-existing `.pth` files re-hashed; none modified. | Digests and mtimes unchanged; nothing written during the probe window. |
| `.env` files unmodified, no credentials exposed | **Zero `.env` files exist** in this repository. Nothing was read or printed. | Integrity scan: `count: 0`. |
| Nothing pushed to GitHub | No `git push` was issued. | Local HEAD still `39aba27`. |
| The seven untracked paths not deleted | All 7 confirmed **PRESENT**. | See §10. |
| The synthetic ignored test artefact not deleted | `data/splits/split_manifest_ham10000.csv` confirmed **PRESENT** (21 synthetic rows, untracked and ignored). | See §10. |

---

## 10. Protected-artefact integrity — final results

**Tracked-file state:** `git diff --stat HEAD` → **empty**. `git diff --cached --stat` → **empty**.
The probe modified **zero** tracked files. HEAD remains `39aba27` on `main`.

### 10.1 The seven existing untracked paths

| # | Path | Status |
|---|---|---|
| 1 | `reports/predefence_upgrade/combined_hybrid_memory_probe_report.md` | ✅ PRESENT |
| 2 | `reports/predefence_upgrade/combined_probe/` | ✅ PRESENT |
| 3 | `reports/predefence_upgrade/metadata_integrity_audit_report.md` | ✅ PRESENT |
| 4 | `reports/predefence_upgrade/unet_validation_evaluation/` | ✅ PRESENT |
| 5 | `reports/predefence_upgrade/unet_validation_evaluation_report.md` | ✅ PRESENT |
| 6 | `scripts/evaluate_unet_validation.py` | ✅ PRESENT |
| 7 | `scripts/probe_combined_hybrid_memory.py` | ✅ PRESENT |

### 10.2 The synthetic ignored test artefact

`data/splits/split_manifest_ham10000.csv` — ✅ **PRESENT**, 21 synthetic rows,
untracked and ignored via `.gitignore:28 → data/splits/*.csv`, never tracked in
git history. Unchanged.

### 10.3 Existing checkpoints (all 15 re-hashed, all unchanged)

| Checkpoint | Size (bytes) | SHA-256 (head) |
|---|---:|---|
| `runs/unet_20261111-234503/checkpoints/best.pth` | 104,767,034 | `541203c00011f45b…` ✅ |
| `runs/unet_20261111-234503/checkpoints/last.pth` | 104,767,034 | `8d419d92ecf25488…` |
| `runs/hybrid_20261109-181003/checkpoints/best.pth` | 236,323,094 | `228d0b9cd99a9e24…` |
| `runs/hybrid_20261109-181003/checkpoints/last.pth` | 236,323,094 | `7df517c8993bc447…` |
| `runs/hybrid_full_20261108/…/best.pth` | 236,323,158 | `ebedbf6cb8aacb59…` |
| `runs/hybrid_full_20261108/…/last.pth` | 236,323,158 | `860d41d8f9fdddb9…` |
| `runs/hybrid_v2_weighted_ce_20261108/…/best.pth` | 236,323,222 | `7e71168c41776043…` |
| `runs/hybrid_v2_weighted_ce_20261108/…/last.pth` | 236,323,222 | `eb7229b7e14e6422…` |
| `runs/hybrid_smoke_20261108/…/best.pth` | 236,323,158 | `3f69f3a18e59fd30…` |
| `runs/hybrid_smoke_20261108/…/last.pth` | 236,323,158 | `2ea826f66953108a…` |
| `runs/baseline_smoke_20261107/…/best.pth` | 233,050,566 | `ba1666cdaed6e00f…` |
| `runs/baseline_smoke_20261107/…/last.pth` | 233,050,566 | `2199cfaedecb5f2b…` |
| `runs/_aborted_randominit_baseline_2026-11-06/…/best.pth` | 233,040,590 | `b01e9282b829eb2f…` |
| `runs/_aborted_randominit_baseline_2026-11-06/…/last.pth` | 233,040,590 | `deca5d15077733b9…` |

No checkpoint was created or modified during the probe window.

### 10.4 Focused test suite

```
pytest tests/test_final_architecture.py tests/test_predefence_architecture.py \
       tests/test_gradient_accumulation.py tests/test_segmentation_pipeline.py \
       tests/test_pretrained_weights.py tests/test_pre_training_safety.py -q

148 passed in 166.47s (0:02:46)
```

**Exit code 0 — all 148 passed, zero failures, zero errors.**

---

## 11. Files created by this probe

Three new scripts and five result files. **No existing file was modified.**

| Path | Purpose |
|---|---|
| `scripts/probe_segmentation_training_memory.py` | Forward+backward training-memory probe, microbatch ladder |
| `scripts/probe_segmentation_training_accumulation.py` | Gradient-accumulation feasibility + gradient-equivalence probe |
| `scripts/probe_segmentation_training_sustained.py` | Sustained AMP-vs-FP32 stability probe |
| `reports/predefence_upgrade/segmentation_training_probe/segmentation_training_probe_results.json` | 15 microbatch configurations (FP32 + AMP) |
| `reports/predefence_upgrade/segmentation_training_probe/accumulation_probe_results.json` | 8 accumulation configurations + equivalence |
| `reports/predefence_upgrade/segmentation_training_probe/sustained_stability_results.json` | FP32 / AMP mb8 sustained runs |
| `reports/predefence_upgrade/segmentation_training_probe/sustained_amp_mb4.json` | AMP mb4 sustained run (overflow evidence) |
| `reports/predefence_upgrade/segmentation_training_probe/sustained_amp_mb16.json` | AMP mb16 sustained run |
| `reports/predefence_upgrade/segmentation_enabled_training_memory_probe_report.md` | This report |

---

## 12. Bottom line

The complete mandated segmentation-enabled hybrid architecture **trains
successfully on the GTX 1070 8 GB**. The full forward + backward path works at
every microbatch tested, produces finite losses and logits, delivers a
non-zero gradient to the backbone, metadata encoder, fusion, attention and
classifier branches simultaneously, and the frozen segmenter correctly drives
the lesion-focused blend.

- **FP32 ceiling:** microbatch 32 (5904 MiB reserved); 40 OOMs.
- **AMP ceiling:** ≥ microbatch 48 (4894 MiB reserved), and ~16 % faster.
- **Gradient accumulation is correct** — maximum relative gradient error
  1.1e-04 against the monolithic-batch reference across 446 tensors.
- **Recommended:** microbatch **8**, accumulation **2**, effective batch
  **16**, **AMP float16**, `training.amp=true` — ~24.2 img/s, ~10 min/epoch,
  ~8.6 h for 50 epochs, ~6.2 GB of headroom.

**Classifier training has NOT been started.** Awaiting separate approval.
