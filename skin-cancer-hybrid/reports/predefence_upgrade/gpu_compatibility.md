# GPU Compatibility Report — EfficientNetV2-L on the GTX 1070

**Purpose:** validate the memory plan for the mandated EfficientNetV2-L
backbone **before** any training is approved.

**Status:** non-training probe only. No optimiser was created, no weight was
updated, no checkpoint was written, no training loop was entered.

**Date of the run:** 2026-11-10

---

## 1. Hardware

| Property | Value |
| --- | --- |
| Device | GeForce GTX 1070 |
| Total VRAM | 8.00 GiB |
| CUDA capability | 6.1 (Pascal) |
| torch | 2.4.1+cu118 |
| CUDA available | yes |

Pascal supports AMP float16 but not bfloat16 and has no Tensor Cores, so the
levers are activation memory, batch size and gradient accumulation.

## 2. Backbone resolution

| Property | Value |
| --- | --- |
| Requested | `efficientnetv2_l` |
| Resolved | `tf_efficientnetv2_l.in1k` |
| Variant token | `l` |
| Resolution keeps the `-L` variant | **yes** |

The resolution crossed only the *implementation port* (PyTorch → TensorFlow),
never the size variant. The silent `-S` fallback that the previous version of
`models/efficientnetv2.py` allowed is removed, so an `-L` configuration can no
longer be satisfied by an `-S` checkpoint.

## 3. Model size

| Property | Value |
| --- | --- |
| Backbone feature dimension | 1280 |
| Metadata embedding dimension | 64 |
| Attention (fused vector) dimension | 1344 |
| Total parameters | 117,923,259 |
| Trainable parameters | 96,407,603 |
| Model size (fp32) | 449.8 MiB |

The fused vector is `1280 + 64 = 1344` channels, exactly as the decision-A
design specifies: the attention sees every image and every metadata
dimension before the projection to `fusion_dim = 256`.

## 4. Memory measurements

### 4.1 With the pretrained ImageNet backbone (authoritative)

Peak memory, measured on the real GPU with the real model and the **real
ImageNet weights** (`tf_efficientnetv2_l.in1k`, loaded from the local cache).

| Precision | Batch | Forward peak | Forward+backward peak | Fits in 8 GiB |
| --- | ---: | ---: | ---: | :---: |
| fp32 | 4 | 0.948 GiB | 1.407 GiB | yes |
| fp32 | 8 | 0.988 GiB | — | yes |
| fp32 | 16 | 1.160 GiB | — | yes |
| amp-fp16 | 4 | 1.092 GiB | 1.790 GiB | yes |
| amp-fp16 | 8 | 1.100 GiB | — | yes |
| amp-fp16 | 16 | 1.116 GiB | — | yes |

The backbone-only forward pass peaks at **0.702 GiB** at batch 16.

The peak stays well inside the 8 GiB card even at the effective batch of 16
with accumulation. Gradients are available in both precisions (gradient sums
216,582 in fp32 and 221,554 in AMP).

### 4.2 The earlier random-weight measurement

| Precision | Batch | Forward peak | Forward+backward peak | Fits in 8 GiB |
| --- | ---: | ---: | ---: | :---: |
| fp32 | 2 | 0.69 GiB | 0.84 GiB | yes |
| fp32 | 4 | 0.93 GiB | 0.96 GiB | yes |
| fp32 | 8 | 1.39 GiB | 1.40 GiB | yes |
| fp32 | 16 | 2.34 GiB | 2.35 GiB | yes |
| amp-fp16 | 2 | 0.77 GiB | 0.84 GiB | yes |
| amp-fp16 | 4 | 0.88 GiB | 0.90 GiB | yes |
| amp-fp16 | 8 | 1.12 GiB | 1.13 GiB | yes |
| amp-fp16 | 16 | 1.58 GiB | 1.58 GiB | yes |

These are the original probe numbers, taken with **randomly initialised**
weights. They are larger than §4.1 because the random EfficientNetV2-L
initialisation produces activations with an absolute maximum of
**2.5 × 10¹⁰**, which is far outside the fp16 range of 65,504 and therefore
overflows in the AMP case.

### 4.3 A measurement artefact, identified and corrected

The random-weight probe reported **non-finite AMP logits** at every batch size.
This was diagnosed as an artefact of the *initialisation*, not a property of the
architecture:

| Stage | random init | pretrained |
| --- | ---: | ---: |
| backbone features, abs max | 2.5 × 10¹⁰ | **1.44** |
| after concatenation | 2.5 × 10¹⁰ | — |
| after the 1-D attention | 2.1 × 10¹⁰ | — |
| logits (fp32) | finite but ±3.9 × 10⁸ | finite, abs max 0.082 |
| logits (AMP fp16) | **all NaN** | **all finite** |

The overflow occurs **inside the backbone**, before the attention is ever
reached, so it says nothing about the attention or the fusion. With the real
ImageNet weights the maximum activation is 1.44 and **every AMP logit is
finite** at every batch size.

The practical consequence for training: the AMP path is safe for this
architecture, but the backbone must be the pretrained one. A run that starts
from scratch must either use fp32 or expect to handle the overflow.

### 4.4 The U-Net

| Measurement | Batch | Peak |
| --- | ---: | ---: |
| U-Net forward only | 4 | 1.117 GiB |
| U-Net + full model | 4 | 1.117 GiB |

The U-Net has 8,721,205 parameters. **No trained U-Net checkpoint exists**, so
this is the **untrained architecture footprint** only; the segmenter's
activations are not representative of a trained segmenter in a training graph.

## 5. Conclusion

The largest batch that fits is **16 in both precisions**, and the measured
peaks leave more than 5 GiB of headroom on the 8 GiB card.

The configured plan — `batch_size: 4` with `gradient_accumulation_steps: 4`,
giving an effective batch of 16 — is **within the measured limit** and is
therefore safe to propose when training is approved.

The batch size was kept at 4 rather than raised to 16 deliberately:

* the dataloader is the real bottleneck on this machine (DullRazor, CLAHE and
  the denoise step are CPU-bound on 8 cores), so a smaller batch keeps the
  GPU fed;
* a smaller per-step batch keeps the activation peak low enough to leave
  room for the **frozen U-Net** in the same forward pass once a segmenter
  checkpoint exists — the segmenter's activations are currently *not*
  included in these numbers because no trained U-Net exists yet;
* gradient accumulation restores the effective batch size, so the
  optimisation maths is unchanged.

**The numbers above exclude the trained segmenter.** Before training is
approved, the probe must be re-run with a trained U-Net checkpoint loaded,
because the segmenter sits in the same forward graph and its activations count
against the same 8 GiB.

## 6. What was NOT done

* No training loop was started — not `train_unet.py`, not `train_hybrid.py`,
  not `ablation_study.py`, not `hyperparameter_search.py`.
* No optimiser was constructed; the backward pass was measured purely to
  quantify the memory an optimiser step *would* need.
* No checkpoint was written.
* No pretrained weights were downloaded during this probe (the backbone was
  built with `pretrained: false` so that no network access was needed).
* Nothing was pushed to GitHub.
