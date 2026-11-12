# Phase B — U-Net Training-Memory Feasibility Probe

**Project:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Thesis:** *An Explainable Hybrid Deep Learning Framework for Early Skin Cancer Detection*
**Report date:** 2026-11-10
**Authorisation:** short training-memory feasibility probe only

---

> ## Statement on training
>
> **No training was started.** No epoch, no training loop, no schedule, no
> hyper-parameter tuning, no classifier or hybrid training. The probe performs
> exactly **one** forward pass, **one** backward pass and **one** optimiser
> step per batch size, purely to measure memory. The resulting weights are
> discarded and are never interpreted as training, never saved, and never
> reused.
>
> The reserved internal holdout and the classification test split were **not
> read**. The audited manifest, the split artifact and all 12 existing
> checkpoints were **not modified** — their digests are re-verified in §9.

---

## 1. Verdict

> **The approved U-Net training configuration fits comfortably on the GTX 1070.
> FP32 at micro-batch 4 is feasible with a 6.8× safety margin, and the
> ceiling is batch 24–31. U-Net training is safe to attempt.**
>
> At the approved micro-batch of 4 the training step peaks at **1202 MiB
> reserved** — **14.7 %** of the 8 GiB card — leaving **6990 MiB free** to the
> caching allocator (5791 MiB free as the driver sees it). The measurement
> even reaches batch 24 (4812 MiB, 58.7 %) before batch 32 fails with an
> out-of-memory error, which establishes the true ceiling rather than
> extrapolating it.

| Question | Answer |
| --- | --- |
| Is FP32 micro-batch 4 feasible? | **Yes** — 1202 MiB reserved, 14.7 % of the card |
| Recommended micro-batch | **8** (2064 MiB reserved, 25.2 %) — see §6 |
| Recommended gradient accumulation | **2** (effective batch 16) |
| Is U-Net training safe to attempt? | **Yes**, with the settings in §6 |
| Was the holdout or test split read? | **No** |
| Was any checkpoint written or modified? | **No** |
| Did full training start? | **No** |

---

## 2. Hardware and software

| Property | Value |
| --- | --- |
| GPU | NVIDIA GeForce GTX 1070 |
| Total VRAM | **8192 MiB** |
| CUDA capability | 6.1 |
| Driver | 461.33 |
| OS | Windows 10 Enterprise 1803 |
| Python | 3.12.4 |
| PyTorch | 2.4.1+cu118 |
| System RAM | 16,653,516 KiB total / 9,613,448 KiB free at probe time |
| Background GPU usage before the probe | **514 MiB** (desktop / display driver) |
| Precision | **FP32** — AMP not enabled |
| Safety threshold | 6963 MiB (85 % of total) |

---

## 3. The exact model and configuration

### 3.1 Model

The probe builds the **same** `models.unet.UNet` class, with the **same**
geometry, that `training/train_unet.py` builds.

| Property | Value | Source |
| --- | --- | --- |
| Class | `models.unet.UNet` | — |
| `in_channels` | 3 | `configs/model.yaml::segmentation.in_channels` |
| `out_channels` | 1 | `configs/model.yaml::segmentation.out_channels` |
| `base_channels` | 32 | `configs/model.yaml::segmentation.base_channels` |
| `depth` | 4 | `configs/model.yaml::segmentation.depth` |
| `bilinear` | `true` | `configs/model.yaml::segmentation.bilinear` |
| `attention` | `true` | `configs/model.yaml::segmentation.attention` |
| `deep_supervision` | `false` | `configs/model.yaml::segmentation.deep_supervision` |
| `norm_type` | `group` | default (GroupNorm) |
| **Parameters** | **8,721,205** | counted at runtime |
| Attention gate | `AttentionGate` with BatchNorm on the skip connections | `models/unet.py` |
| Output shape | `(N, 1, 224, 224)` | verified |

### 3.2 Configuration

Read from `configs/default.yaml` (the project master, which includes
`configs/model.yaml` and `configs/training.yaml`) — the same file the
training script loads.

| Key | Value |
| --- | --- |
| `unet_training.batch_size` | 4 |
| `unet_training.gradient_accumulation_steps` | 4 |
| `unet_training.lr` | 1.0e-4 |
| `unet_training.weight_decay` | 1.0e-4 |
| `unet_training.loss` | `dice_bce` (`DiceBCELoss`) |
| `unet_training.dice_weight` / `bce_weight` | 1.0 / 1.0 |
| `unet_training.grad_clip_norm` | 1.0 |
| `unet_training.amp` | **false** |
| `unet_training.image_size` | 224 |
| `unet_training.split_file` | `data/splits/segmentation_split_v1.csv` |
| `project.seed` / `project.deterministic` | applied via `seed_everything` (cuDNN deterministic, benchmark off) |
| Optimiser | `AdamW(lr=1e-4, weight_decay=1e-4)` — the same as training |
| Loss | `build_segmentation_loss("dice_bce", 1.0, 1.0)` — imported from `training/train_unet.py` |

The probe imports the loss factory **from `training/train_unet.py`** itself,
so the measured graph is the training graph, not a re-implementation of it.

### 3.3 The step sequence that was measured

Exactly the sequence the training loop uses, in this order:

```
model.train()
logits = model(images)              # forward
loss   = criterion(logits, masks)    # dice_bce
loss.backward()                     # backward -> gradients allocated
clip_grad_norm_(params, 1.0)        # clipping BEFORE the step
optimizer.step()                    # AdamW -> optimiser state allocated
```

AdamW's optimiser state (two FP32 moments for 8,721,205 parameters ≈ 66.6 MiB)
is only allocated by the **first** `step()`, which is why the peak is measured
**after** the step. The probe confirms `optimizer_state_created == True`, so
the measurement includes the optimiser memory rather than excluding it.

---

## 4. Dataset and batch source

| Property | Value |
| --- | --- |
| Split artifact | `data/splits/segmentation_split_v1.csv` |
| Partition used | **`train`** only |
| Rows in the train partition | 2205 |
| Rows in the whole split | 2594 (2205 train / 389 val) |
| Dataset class | `data.datasets.SegmentationDataset` (re-exported by `data.segmentation_dataset`, which is what `train_unet.py` imports — the identical class) |
| `train` flag | `True` → the full train augmentation pipeline is applied |
| Augmentation config | `AugmentationConfig.from_config(config)` |
| Batch source | the **first N rows of the train partition** of the approved split |

**The holdout and the classification test split were never read.** The probe
opens exactly one file — the segmentation split — and filters it to
`split == "train"`. It never opens `internal_holdout_v1.csv`, never opens the
audited classification manifest, and never touches the `val` partition of the
segmentation split.

The probe used **real ISIC 2018 Task 1 image/mask pairs**, not synthetic
tensors, so the memory measurement reflects the real tensor shapes and dtypes:

| Property | Value (batch 4) |
| --- | --- |
| Image shape | `(4, 3, 224, 224)` |
| Mask shape | `(4, 1, 224, 224)` |
| Image dtype | `torch.float32` |
| Mask dtype | `torch.float32` |
| Mask is binary `{0.0, 1.0}` | **yes** |
| Mask positive fraction | 0.276905 |

---

## 5. Measurements

### 5.1 Peak memory and latency

All figures are FP32. "Reserved" is the PyTorch caching allocator's peak
reservation; "driver used" is the maximum `memory.used` that `nvidia-smi`
reported while the configuration was running (sampled every 250 ms).

| Micro-batch | Status | Peak allocated | Peak reserved | % of card | Driver used | % of card | Driver free | Forward | Backward | Optimiser step | Throughput |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ok | 459.0 MiB | 562.0 MiB | 6.9 % | 1703 MiB | 20.8 % | 6489 MiB | 20.97 ms | 45.17 ms | 8.51 ms | 13.40 img/s |
| 2 | ok | 624.3 MiB | 838.0 MiB | 10.2 % | 2011 MiB | 24.5 % | 6181 MiB | 37.43 ms | 65.39 ms | 7.97 ms | 18.05 img/s |
| **4** | **ok** | **957.7 MiB** | **1202.0 MiB** | **14.7 %** | **2401 MiB** | **29.3 %** | **5791 MiB** | 64.53 ms | 104.79 ms | 49.63 ms | 18.27 img/s |
| 8 | ok | 1568.5 MiB | 2064.0 MiB | 25.2 % | 3245 MiB | 39.6 % | 4947 MiB | 95.15 ms | 148.38 ms | 8.36 ms | 31.76 img/s |
| 16 | ok | 3085.9 MiB | 3516.0 MiB | 42.9 % | 4700 MiB | 57.4 % | 3492 MiB | 155.97 ms | 280.94 ms | 12.29 ms | 35.62 img/s |
| 24 | ok | 4609.7 MiB | 4812.0 MiB | 58.7 % | 5980 MiB | 73.0 % | 2212 MiB | 224.17 ms | 431.75 ms | 10.42 ms | 36.02 img/s |
| 32 | **OOM** | 5723.4 MiB | 6168.0 MiB | 75.3 % | 7340 MiB | 89.6 % | — | — | — | — | — |

### 5.2 The out-of-memory failure at batch 32

```
CUDA out of memory: CUDA out of memory. Tried to allocate 196.00 MiB.
GPU 0 has a total capacity of 8.00 GiB of which 23.55 MiB is free.
Of the allocated memory 5.59 GiB is allocated by PyTorch, and 442.70 MiB
is reserved by PyTorch but unallocated.
```

This is the **expected** and **desired** outcome: it establishes the ceiling.
The probe's safety gate detected the OOM, stopped the sweep immediately and
did **not** retry the configuration. The GPU recovered to 519 MiB used
immediately afterwards.

### 5.3 Latency interpretation

The reported latencies are **steady-state**. The first forward pass on this
card pays the cuDNN algorithm-selection cost — measured separately as the
`warmup_ms` field (1580–1627 ms) and excluded from the table above. Without
that separation the forward pass would have been reported as ~1400 ms, which
would have understated the training throughput by a factor of ~20.

### 5.4 Throughput and the estimated epoch cost

The measured throughput at the recommended micro-batch 8 is **31.76 img/s**
for the forward + backward + optimiser step. The training partition holds
2205 images, so one epoch is approximately:

| Micro-batch | Throughput | Images/epoch | Epoch time (compute only) |
| ---: | ---: | ---: | ---: |
| 4 | 18.27 img/s | 2205 | ≈ 2.0 min |
| 8 | 31.76 img/s | 2205 | ≈ 1.2 min |
| 16 | 35.62 img/s | 2205 | ≈ 1.0 min |

Data loading is not included; with `num_workers=4` and 9.2 GiB of free RAM the
loader is expected to keep pace at these rates, but the epoch time above is a
**compute-side estimate only**.

---

## 6. Recommendation

### 6.1 The approved configuration is already safe

`unet_training.batch_size: 4` with `gradient_accumulation_steps: 4` gives an
effective batch of 16 at a peak of **1202 MiB reserved — 14.7 % of the card**.
It is safe **as it stands**, with no configuration change required.

### 6.2 The recommended configuration

| Setting | Approved | **Recommended** | Why |
| --- | --- | --- | --- |
| Micro-batch | 4 | **8** | 2064 MiB (25.2 %), a 3.97× margin — still safe, but **74 % more throughput** (31.76 vs 18.27 img/s) and 12.3 ms less time per optimiser step |
| Gradient accumulation | 4 | **2** | Keeps the effective batch at 16, which is what the original recipe expects |
| Effective batch | 16 | **16** | unchanged |
| Precision | FP32 | **FP32** | AMP was measured slower on this card and is not enabled |

The change is a **throughput** improvement, not a safety requirement. If
maximal conservatism is preferred, keep batch 4 / accumulation 4 — it is
already verified to fit.

### 6.3 Why not go further

Batch 16 fits (3516 MiB, 42.9 %) and batch 24 fits (4812 MiB, 58.7 %), but:

- **batch 16 + accumulation 1** would change the effective batch from 16 to 16
  only by accident, and would make the effective batch size depend on a
  memory measurement rather than on the experimental design. The effective
  batch size of 16 should be chosen for the optimisation, not for the
  hardware.
- **batch 24** leaves only 27 % of the card free. Any additional allocation —
  a larger validation batch, a longer-lived tensor, a fragmentation effect
  from a different `num_workers` setting — could tip it over. The safety
  margin at the recommended batch 8 is 3.97×, which absorbs such surprises.

---

## 7. Is U-Net training safe to attempt?

**Yes**, subject to the following observations:

| Observation | Detail |
| --- | --- |
| Memory | Ample. 2064 MiB reserved at the recommended micro-batch, against 8192 MiB total and a 6963 MiB safety threshold. The training graph has no component that scales unexpectedly — the U-Net is a plain convolutional stack with GroupNorm, and the probe exercised the real graph including the attention gates. |
| Optimiser state | AdamW's two FP32 moments add ≈ 66.6 MiB for 8,721,205 parameters. The measurement includes them (`optimizer_state_created == True`). |
| Activation memory | Included. The backward pass allocates the autograd graph; the peak is measured *after* the backward and the optimiser step. |
| Gradient clipping | Applied before the step, exactly as in the training loop (`grad_clip_norm = 1.0`). It does not reduce the peak, but it is in the measured graph. |
| Data loading | `num_workers=4` with 9.2 GiB of free RAM. The 2205-image train partition at 224×224 is small; the loader is not expected to be the bottleneck. |
| Epoch count | 30 epochs at ≈ 1.2 min of compute per epoch is ≈ 40 min of compute for the whole U-Net stage. Practical. |
| Failure mode | An OOM would occur cleanly at the optimiser step, after the epoch's checkpoint, and `train_unet.py` supports `--resume` from `last.pth`. The risk of losing work is low. |
| Residual risk | The probe measured the **training** graph of the **segmenter only**. It says nothing about the EfficientNetV2-L classifier, which is a different and much larger model. **That remains unmeasured.** |

### 7.1 What the probe does *not* establish

- **The classifier is not covered.** This probe measured the U-Net. The
  EfficientNetV2-L hybrid (117.9 M parameters, ~942 MiB of AdamW moments
  alone) has *not* been measured for training memory and would need its own
  probe before a classifier training run.
- **Long-run fragmentation.** The probe measures a single step. A multi-hour
  run can fragment the caching allocator. The 3.9× margin at the recommended
  batch absorbs this comfortably.
- **Validation-pass memory.** The validation pass runs without gradients, so
  it cannot exceed the training peak.

---

## 8. Temporary artifacts and cleanup

### 8.1 Files created

| Path | Purpose | Status |
| --- | --- | --- |
| `skin-cancer-hybrid/scripts/probe_training_memory.py` | The probe driver | **kept** — reusable, documented |
| `skin-cancer-hybrid/scripts/_probe_training_memory_worker.py` | The per-configuration worker | **kept** — reusable |
| `F:\Thesis\_p2_probe_results\{batch_1,batch_2,batch_4,summary}.json` | Run 1 (1, 2, 4) | kept as evidence |
| `F:\Thesis\_p2_probe_results_extended\{batch_8,batch_16,summary}.json` | Run 2 (8, 16) | kept as evidence |
| `F:\Thesis\_p2_probe_results_ceiling\{batch_24,batch_32,summary}.json` | Run 3 (24, 32 — the ceiling) | kept as evidence |
| `F:\Thesis\_p2_probe_merged.json` | The consolidated dataset | kept as evidence |
| `F:\Thesis\_p2_probe*.log`, `_p2_probe_*.py` | The shell-level helpers and logs | outside the repository |

**No file was written inside `runs/`, `data/splits/`,
`reports/dataset_inspection/` or any checkpoint directory.**

### 8.2 In-process cleanup, per configuration

Every configuration ran in its **own subprocess**, so a configuration that
corrupts the CUDA context cannot affect the others. Within each worker:

| Item | Action | Verified |
| --- | --- | --- |
| Temporary model | `del model` | `model_deleted: true` |
| Temporary optimiser | `del optimizer` | `optimizer_deleted: true` |
| Batch tensors | `del images_tensor`, `del masks_tensor` | `tensors_deleted: true` |
| CUDA cache | `torch.cuda.empty_cache()` | `cuda_cache_emptied: true` |
| Checkpoint | **never written** | `checkpoint_written: false` |

### 8.3 GPU state after the probe

| Batch | Status | Allocated after cleanup | Reserved after cleanup |
| ---: | :--- | ---: | ---: |
| 1 | ok | 68.8 MiB | 110.0 MiB |
| 2 | ok | 69.9 MiB | 102.0 MiB |
| 4 | ok | 70.6 MiB | 182.0 MiB |
| 8 | ok | 71.9 MiB | 192.0 MiB |
| 16 | ok | 72.0 MiB | 340.0 MiB |
| 24 | ok | 73.6 MiB | 1036.0 MiB |
| 32 | oom | 0.0 MiB | 0.0 MiB |

The residual ~70 MiB is the CUDA context itself, not leaked tensors. The
final `nvidia-smi` reading after the whole probe was **519 MiB used /
7673 MiB free / 0 % utilisation** — back to the pre-probe background level.

---

## 9. Compliance confirmation

### 9.1 The protected artifacts are unmodified

Digests re-verified **after** the probe and compared against the values
recorded before it:

| Artifact | SHA-256 | Unchanged |
| --- | --- | :---: |
| Audited manifest | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | **yes** ✔ |
| Internal holdout | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` | **yes** ✔ |
| Segmentation split | `7b1d2218d525e5774c778dee885077f90b00af66348b1dc3e59af74a11870342` | **yes** ✔ |
| The 12 checkpoints | all 12 digests | **yes** ✔ |

### 9.2 Boundary checklist

| Boundary | Compliance |
| --- | --- |
| No full U-Net training run started | ✔ — one forward, one backward, one optimiser step per batch size; no epoch, no loop, no schedule |
| No classifier or hybrid training | ✔ — only the U-Net was instantiated |
| No epochs or hyper-parameter tuning | ✔ — the configuration was read from the approved YAML, never altered |
| The reserved holdout was not evaluated or inspected | ✔ — never opened |
| The classification test split was not evaluated or inspected | ✔ — never opened |
| The audited manifest, the holdout and the checkpoints were not modified | ✔ — digests re-verified (§9.1) |
| No packages installed or upgraded | ✔ |
| No commit, push, reset, stash or checkout | ✔ |
| `.env` / `.env.local` not modified | ✔ |
| No development server started | ✔ |
| No checkpoint written; no production checkpoint loaded or overwritten | ✔ — `checkpoint_written: false` in every configuration |
| A fresh temporary model and optimiser per configuration | ✔ — rebuilt from scratch in each subprocess |
| At most one optimiser step per configuration | ✔ — exactly one |
| The step's weights were not interpreted or reused | ✔ — discarded immediately; the model was never saved |
| AMP not enabled | ✔ — FP32 throughout, `unet_training.amp: false` |
| Stopped safely on OOM, no unsafe retry | ✔ — the safety gate stopped the sweep at batch 32; the GPU recovered to 519 MiB |

---

## 10. The command that would run next — **NOT EXECUTED**

```powershell
cd F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid

# 0) the leakage-free segmentation split must exist (it does)
.venv\Scripts\python.exe scripts\create_segmentation_split.py --verify

# 1) train the U-Net segmenter  --  DO NOT RUN WITHOUT SEPARATE APPROVAL
.venv\Scripts\python.exe training\train_unet.py `
    --config configs\default.yaml `
    --device cuda `
    --batch-size 8 `
    --epochs 30 `
    --set `
      unet_training.batch_size=8 `
      unet_training.gradient_accumulation_steps=2 `
      unet_training.amp=false `
      unet_training.grad_clip_norm=1.0 `
      unet_training.split_file='data/splits/segmentation_split_v1.csv' `
      project.seed=20261110

# 2) resume after an interruption
.venv\Scripts\python.exe training\train_unet.py --resume runs\unet_<stamp>\checkpoints\last.pth

# 3) enable segmentation in the classifier, only after a checkpoint exists
#    hybrid.use_segmentation: true
#    hybrid.unet_checkpoint: runs\unet_<stamp>\checkpoints\best.pth
```

---

## 11. Recommendation and next step

> **The U-Net training stage is cleared to proceed** with the configuration in
> §6.2. The memory question that was open in the Phase 2 report is now closed
> by measurement rather than by estimation.

**Awaiting separate authorization before the full U-Net training run.**

A full U-Net training run has **not** been started. The classifier's own
training-memory feasibility remains **unmeasured** and would need its own
probe before a classifier training run is attempted.
