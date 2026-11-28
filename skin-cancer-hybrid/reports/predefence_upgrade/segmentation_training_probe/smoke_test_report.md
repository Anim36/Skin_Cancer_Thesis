# Phase G — One-Epoch Segmentation-Enabled Smoke Test

**Status:** complete. The authorised single epoch ran to completion and every
verification passed. The 50-epoch classifier training was **not** started and
remains unauthorised.

**Date:** 2026-11-13
**Run directory:** `runs/hybrid_20261113-214706/`
**Command:** the previously validated command with only `--epochs` changed from
50 to 1.

---

## 1. Verdict

| # | Safety requirement | Result |
|---|---|---|
| 1 | Exactly one training epoch | **PASS** — `epochs_run: 1`, 1878 micro-batches, one optimiser step per 2 micro-batches |
| 2 | The 50-epoch training was not started | **PASS** — no such run exists; `runs/` contains only the aborted 1-epoch attempt and this run |
| 3 | No access to classification test/holdout data | **PASS** — the trainer binds `train_loader, val_loader, _`; the test loader is never iterated; no test metric appears in the history, the summary or the log |
| 4 | Audited manifest and splits unmodified | **PASS** — manifest SHA-256 unchanged; internal holdout SHA-256 unchanged; segmentation split unchanged |
| 5 | No existing checkpoint overwritten | **PASS** — all 14 pre-existing checkpoints intact; the trained U-Net is byte-identical |
| 6 | Fresh, uniquely named run directory | **PASS** — `hybrid_20261113-214706`, created by the timestamped-suffix mechanism |
| 7 | Segmentation checkpoint and EfficientNetV2-L fingerprint verified first | **PASS** — 21/21 pre-flight checks, run before training started |
| 8 | Real training loader returns valid images, masks, metadata | **PASS** — `(8, 3, 224, 224)` float32, labels in `[0, 6]`, metadata `(8, 18)` finite, explicit presence flag present |
| 9 | Finite loss, logits and gradients | **PASS** — every logged step loss finite; loss fell 1.4552 → 0.4566; grad norm 10.77 |
| 10 | Optimiser performs updates; AMP does not skip every step | **PASS** — 446/446 trainable tensors changed, AdamW moments populated, only **2 of 939** optimiser steps skipped (0.21 %) |
| 11 | Validation runs without touching test/holdout | **PASS** — val loss 0.9542, val acc 0.6211, val macro-F1 0.2599 |
| 12 | Throughput, peak VRAM, epoch duration, losses, warnings recorded | **PASS** — §4 below |
| 13 | Post-test integrity checks | **PASS** — 42/42 post-check, 5/5 integrity |

Total: **21/21 pre-flight, 42/42 post-check, 5/5 integrity, 21/21 pre-flight
rerun.**

---

## 2. What was verified before the run

Pre-flight (`scripts/verify_smoke_preflight.py`, report
`smoke_preflight.json`) — **21/21 PASS, "READY TO RUN"**:

* U-Net checkpoint SHA-256 `541203c0…7b935` — matches the recorded value.
* Audited manifest SHA-256 `7d49ab5f…91a2` — matches the recorded value.
* Backbone resolves to `tf_efficientnetv2_l.in1k`; pretrained fingerprint
  `049d6eee229b4ab1` matches the recorded value; source `timm/tf_efficientnetv2_l.in1k`.
* Segmentation enabled with the trained U-Net; segmenter frozen (8 721 205
  params, 0 gradient).
* Decision-A attention: `vector_channel` on `fused_vector`; 7-class head in
  the mandated order; `lesion_focused` blend.
* Loader: micro-batch 8, accumulation 2 → effective batch 16, 4 workers.
* First real batch: images `(8, 3, 224, 224)` float32 in `[-2.118, 2.623]`,
  labels `[0, 4]`, metadata `(8, 18)` finite, datasets `{HAM10000, ISIC2019}`.

---

## 3. What the run produced

```
splits        : train 15024 | validation 3077 | test 3118 (never loaded)
model         : params 126,642,672 | classes 7 | metadata_dim 18
                attention=vector_channel | segmentation ENABLED
loss          : weighted_focal gamma=2.0
                class weights [0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]
epoch 0       : train_loss 1.0822 | train_acc 0.5080 | train_f1 0.2367
                val_loss   0.9542 | val_acc   0.6211 | val_f1   0.2599
best metric   : 0.2599 (val_macro_f1)
exit code     : 0
```

The model learned within the single epoch: training accuracy rose
monotonically from 0.0000 to 0.5080, and the loss fell from 1.4552 to 0.4566.

Artefacts in `runs/hybrid_20261113-214706/`: `checkpoints/best.pth` (1 280.8 MB),
`checkpoints/last.pth` (1 280.8 MB), `checkpoints/metadata_encoder.pkl`,
`config.yaml`, `training_history.csv`, `training_summary.json`,
`train_hybrid.log`, `tensorboard/`.

---

## 4. Measured performance

| Metric | Value |
|---|---|
| Epoch duration | **2452.3 s (40.9 min)** — train + validation |
| Observed throughput | **6.13 img/s** (15 024 images / 2452 s) |
| Micro-batches | 1878 (15 024 / 8) |
| Optimiser steps | 939 (accumulation 2) |
| Peak VRAM, real train step | **2098 MiB reserved** (2010.5 MiB allocated) |
| VRAM headroom | **6094 MiB of 8192 MiB** |
| GPU-only floor (from prior probes) | 24.0 img/s → 10.4 min/epoch |
| **CPU pipeline floor (4 workers)** | **~36 min/epoch → 30.2 h for 50 epochs** |

### 4.1 The bottleneck is the CPU, not the GPU

The GPU probe measured 24.0 img/s for this exact model, precision and batch
configuration on tensors already in memory. The real run achieved 6.13 img/s.
The gap is the CPU preprocessing pipeline, which runs on a **4-core / 8-thread
i7-7700** while the GPU waits.

Per-stage attribution, measured on real 600×450 images (`stage_attribution.json`):

| Stage | ms/image | Share |
|---|---|---|
| `cv2.imread` decode | 7.53 | 1.3 % |
| DullRazor hair removal (**at original resolution**) | 134.51 | 23.2 % |
| CLAHE on the L channel (224×224) | 3.93 | 0.7 % |
| **`fastNlMeansDenoisingColored` (224×224)** | **432.06** | **74.7 %** |
| normalise (224×224) | 0.65 | 0.1 % |
| **deterministic total** | **578.69** | 100 % |

Worker sweep on the real loader (`worker_sweep.json`):

| Workers | Throughput | Epoch | 50 epochs |
|---|---|---|---|
| 4 | 7.31 img/s | 34.3 min | 28.6 h |
| 6 | 8.79 img/s | 28.5 min | 23.7 h |
| 8 | 8.53 img/s | 29.3 min | 24.5 h |

The denoiser is the single dominant cost. With denoising disabled the loader
reaches **95.96 img/s** (6 workers) — the pipeline floor falls from ~24 min to
~2.6 min per epoch (`denoise_lever.json`).

### 4.2 Why `denoise: true` matters for the thesis

`preprocessing.denoise: true` is the **final-architecture** setting; the
V1/V2/V3 checkpoints were trained with `denoise: false`. This was a
deliberate, documented change (`implementation_report.md` §"Denoising
configuration"), and `configs/default_legacy_v1.yaml` preserves the legacy
distribution. Switching it off now would change the input distribution of the
primary experiment and break comparability with the legacy runs — **it is not
a free speed-up**.

The deterministic stages were verified **bit-identical on repeat calls**
(10/10 samples, max delta exactly 0.0), so they are a pure function of the
file. A preprocessed-image cache (≈4.5 GB float16, ≈19 min to build with 6
workers) would move epochs 2…50 to the GPU floor, ≈8.7 h for 50 epochs.

---

## 5. Warnings recorded during the run

* `lesion_duration`, `family_history`, `skin_type` are structurally
  unavailable in HAM10000 / ISIC2018 / ISIC2019 and are **not imputed**.
* HAM10000 location mapping: 8368/10012 mapped (83.6 % usable).
* ISIC2019 location mapping: 11068/11207 mapped (98.8 % usable).
* Metadata coverage of the training split: **15 015 of 15 024 samples carry
  clinical metadata (99.94 %)**; 9 samples do not (all ISIC2019, class 1). The
  learned missing-metadata embedding is therefore exercised, though barely.

---

## 6. Integrity after the test

* Manifest, internal holdout and segmentation split: SHA-256 unchanged.
* Trained U-Net checkpoint: byte-identical (`541203c0…7b935`).
* 16 checkpoints total: 14 pre-existing (oldest 2026-11-06, newest
  2026-11-09) + 2 new in this run. No pre-existing checkpoint was written
  during the run window.
* Git: no source file was modified. The only new files are the verification
  scripts and the probe reports under
  `reports/predefence_upgrade/segmentation_training_probe/`.

---

## 7. The exact proposed full-training command

**Not run. Awaiting explicit approval.**

```bat
cd /d F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid

.venv\Scripts\python.exe -u training\train_hybrid.py ^
  --audited-manifest reports\dataset_inspection\master_dataset_manifest_split_v1.1.csv ^
  --device cuda ^
  --epochs 50 ^
  --batch-size 8 ^
  --set hybrid.use_segmentation=true ^
        hybrid.unet_checkpoint=runs/unet_20261111-234503/checkpoints/best.pth ^
        training.gradient_accumulation_steps=2 ^
        training.amp=true ^
        hardware.num_workers=4
```

This is the smoke-test command with `--epochs` changed from 1 to 50 and
nothing else.

### 7.1 Cost of the command as written

At the measured 6.13 img/s: **2452 s/epoch → ≈34 h for 50 epochs**, of which
≈21 h is the GPU sitting idle waiting for the CPU pipeline. With 6 workers
instead of 4 the estimate is ≈23.7 h.

### 7.2 Recommended change to the command

Adding `hardware.num_workers=6` is a pure I/O change — it does not alter the
method, the data, the split or the optimisation maths — and is worth ≈4 h on
the measured sweep.

### 7.3 The larger decision

`preprocessing.denoise: true` is the audited final-architecture setting, but
it costs ≈75 % of the CPU pipeline. With 14 days left and a ≈34 h training
run, three options exist, in increasing order of methodological risk:

| Option | Change | 50-epoch cost | Method impact |
|---|---|---|---|
| **A** | `hardware.num_workers=6` only | ≈23.7 h | none |
| **B** | A + a preprocessed-image cache of the deterministic stages | ≈8.7 h + 0.3 h build | none (verified bit-identical), but adds a cache artefact and a code change |
| **C** | A + `preprocessing.denoise=false` | ≈2.6 h/epoch, ≈2.2 h total | **changes the input distribution** away from the audited final architecture and away from the legacy runs |

Option **B** is the only one that recovers the time without touching the
method, but it requires a source change (a cache-aware dataset), which the
current authorisation explicitly forbids ("Do not modify source code unless a
blocking defect is found"). Option **C** is a configuration change but it
breaks comparability with the V1/V2/V3 checkpoints and with the
`complete_architecture_roadmap.md` specification.

---

## 8. Findings that need a decision

1. **No blocking defect was found.** The pipeline, the trainer, the checkpoint
   format, the AMP path and the gradient accumulation all behaved correctly.
2. **The training-time cost was not previously quantified.** The
   `gpu_compatibility.md` report noted the dataloader "is the real bottleneck
   on this machine" but the denoiser's 74.7 % share was not measured. The
   50-epoch estimate of ≈34 h was not previously available.
3. **A benign operational issue:** the run was killed once at step 60/1878
   because the calling shell was torn down. The run was relaunched detached
   (`start /b`) and completed cleanly. No artefact was corrupted; the aborted
   attempt's directory `hybrid_20261113-213752` contains no checkpoints and
   can be removed.
4. **Verification scripts were added** (no source file was modified):
   `scripts/verify_smoke_preflight.py`, `scripts/verify_smoke_postcheck.py`,
   `scripts/verify_smoke_integrity.py`, `scripts/verify_amp_behaviour.py`,
   `scripts/measure_metadata_coverage.py`,
   `scripts/measure_loader_bottleneck.py`,
   `scripts/attribute_stage_costs.py`, `scripts/measure_denoise_lever.py`,
   `scripts/sweep_workers_and_vram.py`, `scripts/measure_real_step_vram.py`.

---

## 9. Artefacts

| File | Content |
|---|---|
| `reports/predefence_upgrade/segmentation_training_probe/smoke_preflight.json` | 21 pre-flight checks |
| `reports/predefence_upgrade/segmentation_training_probe/smoke_postcheck.json` | 42 post-run checks |
| `reports/predefence_upgrade/segmentation_training_probe/smoke_integrity.json` | 5 integrity checks |
| `reports/predefence_upgrade/segmentation_training_probe/amp_behaviour.json` | AMP scaler behaviour |
| `reports/predefence_upgrade/segmentation_training_probe/worker_sweep.json` | worker sweep + VRAM |
| `reports/predefence_upgrade/segmentation_training_probe/stage_attribution.json` | per-stage CPU cost |
| `reports/predefence_upgrade/segmentation_training_probe/denoise_lever.json` | denoise lever + reproducibility |
| `reports/predefence_upgrade/segmentation_training_probe/real_step_vram.json` | real-step peak VRAM |
| `runs/hybrid_20261113-214706/` | the run itself |
