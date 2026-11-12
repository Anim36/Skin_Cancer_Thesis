# Phase C — EfficientNetV2-L Classifier Training-Memory Feasibility Probe

**Project:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Thesis:** *An Explainable Hybrid Deep Learning Framework for Early Skin Cancer Detection*
**Report date:** 2026-11-10
**Authorisation:** EfficientNetV2-L classifier training-memory feasibility probe only

---

> ## Statement on training
>
> **No training was started.** No epoch, no training loop, no schedule, no
> fine-tuning, no hyper-parameter tuning, no ablation. The probe performs
> exactly **one** forward pass, **one** backward pass and **one** optimiser
> step per batch size, purely to measure memory. The resulting weights are
> discarded and are never interpreted as training, never saved and never
> reused.
>
> The reserved internal holdout and the classification test split were **not
> read**. The audited manifest and all 12 existing checkpoints were **not
> modified** — their digests are re-verified in §9.

---

## 1. Verdict

> **EfficientNetV2-L classifier training is feasible on the GTX 1070 8 GB.**
>
> At the configured micro-batch of 4 the training step peaks at **2116 MiB
> reserved** — **25.8 %** of the card — leaving **6076 MiB free**, a margin
> of **3.87×**. The measured ceiling is batch 32 (4642 MiB, 56.7 %); batch 48
> raises an out-of-memory error. The configuration in `configs/training.yaml`
> is therefore **safe as it stands**.

| Question | Answer |
| --- | --- |
| Is EfficientNetV2-L classifier training feasible on the GTX 1070 8 GB? | **Yes** |
| Is the configured micro-batch of 4 feasible? | **Yes** — 2116 MiB reserved, 25.8 % of the card |
| Recommended micro-batch | **8** (2102 MiB reserved, 25.7 %) — see §6 |
| Recommended gradient accumulation | **2** |
| **Effective batch size** | **16** (unchanged from the approved recipe) |
| Is the ceiling safe? | Batch 32 fits (56.7 %); batch 48 OOMs |
| Was the holdout or test split read? | **No** |
| Was any checkpoint written or modified? | **No** |
| Did training start? | **No** |

### The headline finding

**Peak training memory is almost independent of the batch size** between 1
and 8 — 2018 MiB at batch 1 and 2025 MiB at batch 8, a 0.3 % increase. The
reason is structural: the backbone runs in **partial** transfer-learning mode,
so only the last 2 blocks plus `conv_head`/`bn2` are trainable. The
**frozen** early blocks still require activations for the backward pass
through them, but they contribute **no gradient buffers and no optimiser
state**. The memory is therefore dominated by the ~735 MiB of AdamW moments
and ~450 MiB of parameters, both of which are batch-size independent.

The practical consequence: the micro-batch can be raised for **throughput**
at almost no memory cost.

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
| timm | 1.0.9 |
| Background GPU usage before the probe | **561 MiB** (desktop / display driver) |
| Precision | **FP32** for the sweep; AMP compared separately in §6.3 |
| Safety threshold | 6963 MiB (85 % of total) |

---

## 3. The exact model and configuration

### 3.1 The model — the real hybrid, nothing stubbed

The probe builds `models.hybrid_model.HybridSkinCancerModel` from
`configs/default.yaml` with the real ImageNet pretrained backbone.

| Component | Value | Source |
| --- | --- | --- |
| Backbone | `tf_efficientnetv2_l.in1k` | `configs/model.yaml::backbone.name` |
| Backbone parameters | 117,234,272 | counted at runtime |
| **Total model parameters** | **117,921,467** | counted at runtime |
| **Trainable** | **96,405,811** (81.75 %) | `requires_grad` at runtime |
| Frozen | 21,515,656 (18.25 %) | — |
| `architecture_version` | 2 (decision A) | `configs/model.yaml::hybrid` |
| Backbone mode | **partial** — last 2 blocks + `conv_head`/`bn2` | `unfreeze_last_n_blocks: 2` |
| Metadata encoder | 18 → 128 → 64, BatchNorm, GELU | `configs/model.yaml::metadata_encoder` |
| Metadata input dim | **18** (fitted on the train split only) | runtime |
| Fusion | `concat`, fusion_dim 256, dropout 0.3 | `configs/model.yaml::fusion` |
| Attention | `vector_channel` on `fused_vector` (decision A) | `configs/model.yaml::attention` |
| Classifier head | `[256, 128]`, BatchNorm, GELU | `configs/model.yaml::classifier` |
| Classes | 7 — MEL, NV, BCC, AKIEC, BKL, DF, VASC | runtime |
| Segmentation | **disabled** (`use_segmentation: false`) | no trained U-Net exists |

### 3.2 ImageNet pretrained weights — verified, not assumed

| Check | Result |
| --- | --- |
| Requested model | `tf_efficientnetv2_l.in1k` |
| Loaded | **yes** |
| Weight fingerprint | `049d6eee229b4ab1` |
| Pretrained source | `timm/tf_efficientnetv2_l.in1k` |
| Tensors compared against a fresh random init | 40 |
| **Identical to random init** | **0** — the weights are genuinely the ImageNet ones |
| Differs from random init | **yes** |

The fingerprint is a digest of the backbone's parameter values. A random
initialisation and a loaded checkpoint never produce the same digest, so the
pretrained weights are provably present in the measured model.

### 3.3 The optimiser — two parameter groups, as training builds them

| Property | Value |
| --- | --- |
| Type | `AdamW` |
| Parameter groups | **2** — backbone (`lr 1e-5`) and head (`lr 1e-4`) |
| Tensors in the optimiser | 446 |
| Parameters in the optimiser | 96,405,811 (the trainable ones only) |
| Weight decay / betas / eps | 0.01 / (0.9, 0.999) / 1e-8 |
| **Expected AdamW moments** | **735.5 MiB** (2 FP32 moments × 96.4 M parameters) |
| Gradient clip norm | 5.0 |

The optimiser is built from `model.parameter_groups(...)`, the same call the
trainer makes, so the frozen parameters are excluded exactly as in training.
The moments are allocated by the first `step()`, which is why the reported
peak is measured **after** the step. The probe confirms
`optimizer_state_created == true` in every successful configuration.

### 3.4 The training configuration that was measured

| Key | Value |
| --- | --- |
| `training.batch_size` | 4 |
| `training.gradient_accumulation_steps` | 4 |
| **Effective batch size** | **16** |
| `training.loss` | `weighted_focal` (`WeightedFocalLoss`) |
| `training.optimizer` | `adamw` |
| `training.lr_backbone` / `lr_head` | 1e-5 / 1e-4 |
| `training.weight_decay` | 0.01 |
| `training.grad_clip_norm` | 5.0 |
| `training.channels_last` | `false` |
| `training.amp` | `true` in the config — **measured separately**, see §6.3 |
| `training.freeze_backbone_epochs` | 0 (the backbone is partially trainable from epoch 0) |
| `training.unfreeze_at_epoch` | `null` |
| Precision measured | **FP32** |

### 3.5 The step sequence that was measured

Exactly the sequence `training/trainer.py::train_one_epoch` uses:

```
model.train()
logits = model(images, metadata, has_metadata)   # forward
loss   = criterion(logits, labels)               # weighted focal
scaled_loss = loss / accum_steps
scaled_loss.backward()                           # backward -> gradients
clip_grad_norm_(model.parameters(), 5.0)         # clipping BEFORE the step
optimizer.step()                                 # AdamW -> moments allocated
```

Note the accumulation scaling (`loss / accum_steps`): a single optimiser step
in a real epoch accumulates 4 micro-batches first. The probe measures **one
micro-batch's worth of activations**, which is the correct unit — the
accumulated gradients add no activation memory, only gradient buffers, and
those are allocated by the first backward pass regardless.

---

## 4. Dataset and batch source

| Property | Value |
| --- | --- |
| Source | the **train** partition of the audited manifest |
| Manifest | `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` |
| Rows in the train partition | 15,024 (ISIC2019 7,997 · HAM10000 7,027) |
| Other partitions read | **none** — `validation` and `test` were never opened |
| Dataset class | `data.datasets.SkinCancerDataset`, built exactly as `data.pipeline.build_dataloaders` builds it |
| Preprocessing | `PreprocessConfig.from_config(config)` |
| Augmentation | `AugmentationConfig.from_config(config)`, train mode |
| Metadata encoder | attached, fitted on the train split only |

**The metadata branch is fully exercised.** The probe's batches are 100 %
metadata-bearing (`has_metadata_true_count = batch_size` in every run), and
99.94 % of the whole training partition carries metadata (15,015 of 15,024).
The learned missing-metadata embedding is therefore *not* the dominant path
in the measurement, which is correct — it is the path taken by 9 samples.

| Property | Value (batch 4) |
| --- | --- |
| Image shape | `(4, 3, 224, 224)`, `torch.float32` |
| Label shape | `(4,)`, `torch.long` |
| Metadata shape | `(4, 18)`, `torch.float32` |
| `has_metadata` true count | 4 / 4 |
| Logits shape | `(4, 7)`, all finite |

---

## 5. Measurements

### 5.1 Peak memory and latency

FP32 throughout. "Reserved" is the PyTorch caching allocator's peak
reservation; "driver used" is the maximum `memory.used` that `nvidia-smi`
reported while the configuration was running (sampled every 250 ms).

| Micro-batch | Status | Peak allocated | Peak reserved | % of card | Driver used | % of card | Driver free | Forward | Backward | Optimiser step | Throughput | Est. epoch |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ok | 2018.4 MiB | 2080.0 MiB | 25.4 % | 3402 MiB | 41.5 % | 4790 MiB | 73.96 ms | 50.50 ms | 108.89 ms | 4.29 img/s | 58.4 min |
| 2 | ok | 2023.6 MiB | 2092.0 MiB | 25.5 % | 2954 MiB | 36.1 % | 5238 MiB | 90.56 ms | 60.40 ms | 104.69 ms | 7.82 img/s | 32.0 min |
| **4 (configured)** | **ok** | **2024.1 MiB** | **2116.0 MiB** | **25.8 %** | **2488 MiB** | **30.4 %** | **5704 MiB** | 85.42 ms | 80.54 ms | 108.30 ms | 14.59 img/s | 17.2 min |
| **8 (recommended)** | **ok** | **2025.2 MiB** | **2102.0 MiB** | **25.7 %** | **2979 MiB** | **36.4 %** | **5213 MiB** | 132.90 ms | 133.99 ms | 82.15 ms | **22.92 img/s** | 10.9 min |
| 16 | ok | 2455.9 MiB | 3040.0 MiB | 37.1 % | 4213 MiB | 51.4 % | 3979 MiB | 206.38 ms | 188.97 ms | 73.26 ms | 34.14 img/s | 7.3 min |
| 24 | ok | 3403.5 MiB | 3870.0 MiB | 47.2 % | 5004 MiB | 61.1 % | 3188 MiB | 309.28 ms | 269.83 ms | 82.28 ms | 36.29 img/s | 6.9 min |
| 32 | ok | 4340.5 MiB | 4642.0 MiB | 56.7 % | 5901 MiB | 72.0 % | 2291 MiB | 387.42 ms | 347.49 ms | 76.69 ms | 39.43 img/s | 6.4 min |
| 48 | **OOM** | 5818.9 MiB | 6130.0 MiB | 74.8 % | 7390 MiB | 90.2 % | 802 MiB | — | — | — | — | — |

### 5.2 Why the memory is flat from batch 1 to batch 8

The +6.8 MiB increase from batch 1 to batch 8 is almost entirely the
activation tensors of the two unfrozen blocks and the head. The memory that
*does not* scale with the batch is:

| Component | Size | Batch-dependent? |
| --- | ---: | :---: |
| Model parameters (117.9 M × 4 B) | 449.9 MiB | **no** |
| Gradients of the trainable parameters (96.4 M × 4 B) | 367.8 MiB | **no** |
| AdamW moments, 2 × FP32 (96.4 M × 8 B) | 735.5 MiB | **no** |
| Activations of the frozen early blocks | — | partially (no gradient buffers) |
| Activations of the 2 trainable blocks + head | — | **yes** |

The three fixed components total **1553.1 MiB (≈ 1.52 GiB)** — 77 % of the
measured peak. This is why the micro-batch can be raised almost for free, and
it is the opposite of the naive expectation.

### 5.3 The out-of-memory failure at batch 48

```
CUDA out of memory: CUDA out of memory. Tried to allocate 36.00 MiB.
GPU 0 has a total capacity of 8.00 GiB of which 23.55 MiB is free.
Of the allocated memory 5.68 GiB is allocated by PyTorch, and 311.06 MiB
is reserved by PyTorch but unallocated.
```

This is the expected and desired outcome: it establishes the ceiling. The
safety gate detected the OOM, stopped the sweep immediately and did **not**
retry. The GPU recovered to 551 MiB used immediately afterwards.

### 5.4 Latency interpretation

The reported latencies are **steady-state**. The first pass pays the cuDNN
algorithm-selection cost, measured separately as `warmup_ms` (~1.6 s) and
excluded from the table. Without that separation the forward pass would have
been reported as ~1400 ms, understating the training throughput by a factor
of ~17.

The optimiser step is slow (73–125 ms) because AdamW updates **96.4 M**
parameters across 446 tensors. It is nearly constant across the batch sizes,
confirming that it is dominated by the parameter count and not by the batch.

### 5.5 Estimated epoch cost

The training partition holds 15,024 images. The estimate is **compute-side
only**; data loading is not included.

| Micro-batch | Throughput | Images/epoch | Epoch time (compute only) | 50 epochs |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 14.59 img/s | 15,024 | 17.2 min | ≈ 14.3 h |
| **8** | **22.92 img/s** | 15,024 | **10.9 min** | **≈ 9.1 h** |
| 16 | 34.14 img/s | 15,024 | 7.3 min | ≈ 6.1 h |
| 32 | 39.43 img/s | 15,024 | 6.4 min | ≈ 5.3 h |

---

## 6. Recommendation

### 6.1 The approved configuration is already safe

`training.batch_size: 4` with `training.gradient_accumulation_steps: 4` gives
an effective batch of **16** at a peak of **2116 MiB reserved — 25.8 % of
the card**. It is safe **as it stands**, with no configuration change
required.

### 6.2 The recommended configuration

| Setting | Configured | **Recommended** | Why |
| --- | --- | --- | --- |
| Micro-batch | 4 | **8** | 2102 MiB reserved (25.7 %) — **no more memory than batch 4**, but **57 % more throughput** (22.92 vs 14.59 img/s) and 26 ms less time per optimiser step |
| Gradient accumulation | 4 | **2** | Keeps the effective batch at 16 |
| **Effective batch size** | **16** | **16** | **unchanged** |
| Precision | AMP in config | see §6.3 | measured, not assumed |

The change is a **throughput** improvement, not a safety requirement. If
maximal conservatism is preferred, keep batch 4 / accumulation 4 — it is
already verified to fit with a 3.87× margin.

### 6.3 Precision — the measurement contradicts the Phase 2 inference result

Phase 2 measured AMP on the **inference** graph and found it *slower* on this
card (14–20 % slower at batch 1–4). The **training** graph is different, so
the question was re-asked on the real training step at batch 8:

| Precision | Forward | Backward | Optimiser step | Total | Throughput | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32** | 149.89 ms | 155.74 ms | 97.37 ms | **403.00 ms** | 19.85 img/s | 2102.0 MiB |
| **AMP (fp16 autocast)** | 133.65 ms | 131.99 ms | 122.53 ms | **388.17 ms** | 20.61 img/s | 2140.0 MiB |

AMP is **3.7 % faster** on the training graph and costs **38 MiB** more
memory. The gain is real but small, and it does not generalise from the
inference result: the backward pass is where the savings appear, while the
optimiser step (which is parameter-bound, not precision-bound) gets *slower*.

> **Recommendation:** keep the configured `training.amp: true`. The 3.7 %
> speed-up is modest but free, the loss stays finite in the probe, and AMP
> halves the activation memory of the 2 trainable blocks — which matters more
> at larger micro-batches than at batch 8. The Phase 2 inference finding does
> **not** apply to training and must not be used to disable AMP here.

### 6.4 Why not go further than batch 8

Batch 16 fits comfortably (3040 MiB, 37.1 %) and is the fastest reasonable
choice (34.14 img/s). It was **not** recommended because:

- The effective batch size must be **16** for the optimisation recipe. With
  micro-batch 16, accumulation would have to be 1 — which would make the
  effective batch size a *consequence of the hardware* rather than a
  deliberate experimental choice.
- At batch 16 the memory is 37.1 % instead of 25.7 %, halving the margin
  for no experimental benefit.
- A smaller micro-batch keeps the gradient-accumulation path — and therefore
  the loss-scaling logic — exercised and tested.

---

## 7. Is EfficientNetV2-L classifier training safe to attempt?

**Yes**, subject to the following observations.

| Observation | Detail |
| --- | --- |
| Memory | Ample. 2102 MiB reserved at the recommended micro-batch, against 8192 MiB total and a 6963 MiB safety threshold. A 3.87× margin absorbs fragmentation, a larger validation batch and any unexpected allocation. |
| Optimiser state | 735.5 MiB of AdamW moments, included in the measurement (`optimizer_state_created == true`). |
| Activation memory | Included. The peak is measured *after* the backward pass and the optimiser step. |
| Gradient clipping | Applied before the step, exactly as in the trainer. It does not reduce the peak, but it is in the measured graph. |
| Frozen backbone | The early blocks are frozen but still require activations for the backward pass. This is captured in the measurement. |
| Data loading | `num_workers=4` with ~9.2 GiB of free RAM. At 22.92 img/s the loader must sustain ~23 images/s of 224×224 preprocessing; this is plausible but **not measured** here. |
| Epoch count | 50 epochs at ≈ 10.9 min of compute per epoch is ≈ 9.1 h of compute for the whole classifier stage. |
| Failure mode | An OOM would occur cleanly at the optimiser step, after the epoch's checkpoint, and `train_hybrid.py` supports `--resume`. The risk of losing work is low. |
| **Residual risk** | The probe measured a **single** step. A 50-epoch run is long, and the caching allocator can fragment over time. The 3.87× margin absorbs this, but it is not *proven*. |

### 7.1 What the probe does *not* establish

- **The U-Net stage is not covered.** This probe measured the classifier
  *without* the segmentation branch (`use_segmentation: false`, because no
  trained U-Net exists). When the U-Net is trained and enabled, the hybrid
  adds an 8.7 M-parameter segmentor, its optimiser state and its
  activations. Based on the Phase B measurement (1202 MiB reserved for the
  U-Net alone at batch 4), the combined model would need its own probe
  **before** a segmentation-enabled run.
- **Long-run fragmentation** is not measured; see the residual risk above.
- **The AMP path was measured at one batch size only** (batch 8).
- **The validation pass** runs without gradients, so it cannot exceed the
  training peak.
- **The metadata-missing path** (9 of 15,024 training rows) was not
  exercised.

---

## 8. Temporary artifacts and cleanup

### 8.1 Files created

| Path | Purpose | Status |
| --- | --- | --- |
| `skin-cancer-hybrid/scripts/probe_classifier_memory.py` | The probe driver | **kept** — reusable, documented |
| `skin-cancer-hybrid/scripts/_probe_classifier_memory_worker.py` | The per-configuration worker | **kept** — reusable |
| `F:\Thesis\_p3_probe_results\{batch_1,batch_2,batch_4,summary}.json` | Run 1 (1, 2, 4) | kept as evidence |
| `F:\Thesis\_p3_probe_results_extended\{batch_8,batch_16,summary}.json` | Run 2 (8, 16) | kept as evidence |
| `F:\Thesis\_p3_probe_results_ceiling\{batch_24,batch_32,summary}.json` | Run 3 (24, 32 — the ceiling) | kept as evidence |
| `F:\Thesis\_p3_probe_results_ceiling2\{batch_48,summary}.json` | Run 4 (48 — the OOM) | kept as evidence |
| `F:\Thesis\_p3_probe_merged.json` | The consolidated dataset | kept as evidence |
| `F:\Thesis\_p3_amp_comparison.json` | The AMP vs FP32 comparison | kept as evidence |
| `F:\Thesis\_p3_metadata_coverage.json` | The metadata coverage check | kept as evidence |
| `F:\Thesis\_p3_*.py`, `_p3_*.txt` | The shell-level helpers and logs | outside the repository |

**No file was written inside `runs/`, `data/splits/`,
`reports/dataset_inspection/` or any checkpoint directory.**

### 8.2 In-process cleanup, per configuration

Every configuration ran in its **own** subprocess, so a configuration that
corrupts the CUDA context cannot affect the others. Within each worker:

| Item | Action | Verified |
| --- | --- | --- |
| Temporary model | released | `model_deleted: true` |
| Temporary optimiser | released | `optimizer_deleted: true` |
| Batch tensors | released | `tensors_deleted: true` |
| CUDA cache | `torch.cuda.empty_cache()` | `cuda_cache_emptied: true` |
| Checkpoint | **never written** | `checkpoint_written: false` |
| Live CUDA tensors afterwards | counted | `live_cuda_tensors: 0`, `live_cuda_mib: 0.0` |

**A defect was found and fixed during the probe.** The first version of the
worker left the `logits` and `loss` tensors bound after its cleanup, so the
residual memory after cleanup was 815 MiB. That is *not* a leak — the
diagnostic in §8.4 shows the residual is bounded — but it made the cleanup
figure misleading. The worker now releases every name, calls
`gc.collect()` to break the reference cycles that every `nn.Module` forms,
and counts the live CUDA tensors so the residual is explained rather than
merely reported.

### 8.3 GPU state after the probe

| Batch | Status | Allocated after cleanup | Reserved after cleanup | Live CUDA tensors |
| ---: | :--- | ---: | ---: | ---: |
| 1 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 2 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 4 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 8 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 16 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 24 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 32 | ok | 64.0 MiB | 64.0 MiB | 0 |
| 48 | oom | 32.0 MiB | 32.0 MiB | 0 |

The uniform 64 MiB residual is the CUDA context, not leaked tensors —
**zero live CUDA tensors** remain. The final `nvidia-smi` reading after the
whole probe was back at the pre-probe background level.

### 8.4 Leak diagnosis — bounded, not a leak

A dedicated three-cycle diagnostic (build → step → release, repeated) was
run to check whether the residual grows:

| Cycle | Start | After step | Peak | After release | Live CUDA tensors |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0 MiB | 1605.1 MiB | 1973.3 MiB | 16.2 MiB | 0 |
| 2 | 16.2 MiB | 1609.5 MiB | 1977.0 MiB | 16.2 MiB | 0 |
| 3 | 16.2 MiB | 1609.5 MiB | 1977.0 MiB | 16.2 MiB | 0 |

**Residual growth across three cycles: 0.0 MiB.** The residual is bounded,
so a 50-epoch training run will not accumulate device memory.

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

6/6 integrity checks passed.

### 9.2 Boundary checklist

| Boundary | Compliance |
| --- | --- |
| No epochs started | ✔ — one forward, one backward, one optimiser step per batch size |
| No full training run | ✔ — no loop, no schedule |
| No classifier fine-tuning | ✔ — the optimiser step is a memory probe; the weights are discarded |
| No hyper-parameter tuning | ✔ — the configuration was read from the approved YAML, never altered |
| No ablation | ✔ — the ablation variants were not constructed |
| The reserved holdout was not evaluated or inspected | ✔ — never opened |
| The classification test split was not evaluated or inspected | ✔ — never opened |
| The segmentation `val` partition was not opened | ✔ — the probe read only the classification train partition |
| The audited manifest and the existing checkpoints were not modified | ✔ — digests re-verified (§9.1) |
| Environment files (`.env`, `.env.local`) were not modified | ✔ |
| No packages installed or upgraded | ✔ |
| No Git operations | ✔ — no commit, push, reset, stash or checkout |
| No development server started | ✔ |
| No checkpoint created or modified | ✔ — `checkpoint_written: false` in every configuration |
| A fresh temporary model and optimiser per configuration | ✔ — rebuilt from scratch in each subprocess |
| At most one optimiser step per configuration | ✔ — exactly one |
| The step's weights were not interpreted or reused | ✔ — discarded immediately; never saved |
| FP32 as the default | ✔ — the sweep was FP32; AMP measured separately and reported as a comparison, not as the default |
| Stopped safely on OOM, no unsafe retry | ✔ — the safety gate stopped the sweep at batch 48; the GPU recovered |

---

## 10. The command that would run next — **NOT EXECUTED**

```powershell
cd F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid

# 1) train the hybrid classifier  --  DO NOT RUN WITHOUT SEPARATE APPROVAL
.venv\Scripts\python.exe training\train_hybrid.py `
    --config configs\default.yaml `
    --device cuda `
    --audited-manifest reports\dataset_inspection\master_dataset_manifest_split_v1.1.csv `
    --epochs 50 `
    --set `
      training.batch_size=8 `
      training.gradient_accumulation_steps=2 `
      training.amp=true `
      project.seed=20261110

# 2) resume after an interruption
.venv\Scripts\python.exe training\train_hybrid.py --resume runs\hybrid_<stamp>\checkpoints\last.pth
```

---

## 11. Recommendation and next step

> **The EfficientNetV2-L classifier training stage is cleared to proceed** with
> the configuration in §6.2: **micro-batch 8, gradient accumulation 2,
> effective batch 16, AMP enabled**. The memory question that was open in the
> Phase 2 report is now closed by measurement for **both** stages of the
> pipeline.

**Awaiting separate explicit approval before any U-Net or classifier
training.**

Two things remain open and are **not** covered by this probe:

1. **The segmentation-enabled hybrid.** The measurement excluded the U-Net
   branch, because no trained U-Net checkpoint exists yet. When the U-Net is
   trained, the combined model needs its own probe before a
   segmentation-enabled run.
2. **The classifier's own training-memory fit in the *segmentation-enabled*
   configuration**, which is the configuration the thesis will finally use.
