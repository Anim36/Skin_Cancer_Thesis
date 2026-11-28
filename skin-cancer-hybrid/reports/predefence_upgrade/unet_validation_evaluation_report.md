# U-Net Validation Evaluation and Segmentation Figures

**Phase E — Validation-partition evaluation of the trained U-Net segmenter**
**Repository:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Checkpoint:** `runs/unet_20261111-234503/checkpoints/best.pth` (epoch 29)
**Evaluation partition:** 389 validation images (ISIC 2018 Task 1)
**Status:** ✅ **COMPLETE** — mean Dice **0.8894**, median Dice **0.9297**, mean IoU **0.8170**

> **Scope statement.** This phase performed **evaluation only**. No training,
> fine-tuning, optimiser step or backward pass took place. The model was
> loaded with `load_state_dict(strict=True)`, put into `model.eval()`, and
> every forward pass ran inside `torch.inference_mode()`. Only the
> segmentation **validation** partition was read; the reserved
> classification holdout and the classification test split were never
> opened. These results describe agreement with the ISIC 2018 Task 1 expert
> annotations on held-out images and **make no claim of clinical validity**.

---

## 1. Exact command executed

```powershell
cd F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid
.venv\Scripts\python.exe scripts\evaluate_unet_validation.py `
  --checkpoint runs\unet_20261111-234503\checkpoints\best.pth `
  --split-file data/splits/segmentation_split_v1.csv `
  --split val `
  --output-dir reports\predefence_upgrade\unet_validation_evaluation `
  --device cuda `
  --batch-size 8
```

The script is `scripts/evaluate_unet_validation.py` (new, added by this
phase). It performs no training by construction: it contains no optimiser,
no `loss.backward()` and no `scheduler` call.

---

## 2. Checkpoint verification

| Check | Result |
|---|---|
| Checkpoint path | `runs/unet_20261111-234503/checkpoints/best.pth` |
| SHA-256 | `541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935` |
| Size | 104,767,034 bytes |
| Epoch stored in the checkpoint | **29** (the best-validation epoch) |
| Stored `best_dice` | 0.8729598360315552 |
| Stored `metrics` | train_loss 0.1193, val_loss 0.2991, val_dice 0.8730, val_iou 0.7841, val_pixel_accuracy 0.9585 |
| `load_state_dict(strict=True)` | **succeeded** — no missing or unexpected keys |
| Model parameters rebuilt from the checkpoint | **8,721,205** (base 32, depth 4, bilinear, attention, no deep supervision) |
| Image size | 224 × 224 |
| Mode | `model.eval()` |
| Inference context | `torch.inference_mode()` |

The model geometry was read out of the checkpoint's own stored
configuration rather than assumed, so the evaluated architecture is
guaranteed to be the one that was trained.

---

## 3. Evaluation methodology

The methodology is the project's existing one — nothing was re-derived,
re-tuned or re-thresholded.

| Element | Value | Source |
|---|---|---|
| Binarisation threshold | **0.5** | the project's constant; the loss, the early-stopping monitor and the training-loop metric all use 0.5 |
| Metrics | Dice, IoU, pixel accuracy, sensitivity, specificity | `evaluation/segmentation_metrics.py` (`compute_segmentation_metrics`) |
| Preprocessing | deterministic resize to 224 × 224, ImageNet normalisation, nearest-neighbour mask resize | `data/datasets.py::SegmentationDataset` with `train=False` |
| Augmentation | none (validation pipeline is a plain resize) | `build_val_augmentations` |
| Split | `segmentation_split_v1.csv`, rows where `split == "val"` | the approved artifact, unchanged |
| Iteration order | the split file's row order, batch size 8 | matches the training loop's validation loader |

### 3.1 Agreement with the training run's reported metric

The training report's `val_dice` (0.8730) and this evaluation's mean
per-image Dice (0.8894) differ. The difference is **not** a discrepancy: it
is the aggregation being different, and it is reproducible exactly.

The training loop calls `batch_segmentation_metrics(predictions, targets)`
with a list of *batch* arrays. That function flattens each batch of eight
images into a single array and treats the whole batch as one sample, so the
Dice it reports is a **batch-level** quantity. Reconstructing that quantity
from the per-image table:

| Quantity | Value |
|---|---|
| Training report `val_dice` | 0.8729598360315552 |
| **Batch-level Dice, reconstructed** | **0.8729598360314048** |
| Agreement | **1.5 × 10⁻¹³** — exact to floating-point precision |
| Training report `val_iou` | 0.7841391784500791 |
| **Batch-level IoU, reconstructed** | **0.7841391784496627** |
| Per-image mean Dice (this report) | 0.8894178391274573 |
| Per-image mean IoU (this report) | 0.8169964611870469 |

The batch-level reconstruction matches the training run exactly. The
per-image mean is **higher** because per-image averaging weights every
lesion equally, whereas the batch-level estimator weights every *pixel*
equally — and large lesions contribute far more pixels. Both numbers are
correct for their estimator.

**For the thesis, the per-image figures are the more informative ones**: they
answer "how well is this individual lesion segmented?" without letting
large lesions dominate. Both are reported throughout this document.

---

## 4. Headline results

### 4.1 Distribution over the 389 validation images

| Metric | Mean | Median | Std | Min | p05 | p25 | p75 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dice** | **0.8894** | **0.9297** | 0.1188 | 0.0474 | 0.6892 | 0.8620 | 0.9590 | 0.9780 | 0.9917 |
| **IoU** | **0.8170** | **0.8686** | 0.1538 | 0.0243 | 0.5258 | 0.7575 | 0.9212 | 0.9569 | 0.9835 |
| Pixel accuracy | 0.9583 | 0.9817 | 0.0625 | 0.5295 | 0.8433 | 0.9495 | 0.9927 | 0.9978 | 0.9991 |
| Sensitivity (recall) | 0.9017 | 0.9630 | 0.1473 | 0.0385 | 0.6307 | 0.8691 | 0.9945 | 1.0000 | 1.0000 |
| Specificity | 0.9724 | 0.9938 | 0.0691 | 0.2851 | 0.8723 | 0.9777 | 0.9988 | 1.0000 | 1.0000 |

The median Dice (0.9297) is 0.040 above the mean, and the gap between the
mean and the median is the signature of a small failing tail rather than a
broadly weak model.

### 4.2 Performance bands

| Band | Dice range | Count | Fraction |
|---|---|---:|---:|
| Excellent | 0.90 – 1.00 | 253 | **65.0 %** |
| Good | 0.80 – 0.90 | 84 | 21.6 % |
| Acceptable | 0.70 – 0.80 | 31 | 8.0 % |
| Poor | 0.50 – 0.70 | 12 | 3.1 % |
| Failed | 0.00 – 0.50 | 9 | 2.3 % |

**86.6 %** of validation lesions reach a Dice of 0.80 or better, and
**94.6 %** reach 0.70 or better.

### 4.3 Quality tiers used for the figures

| Tier | Definition | Count | Mean Dice | Median Dice |
|---|---|---:|---:|---:|
| High | Dice ≥ 0.95 | 140 | 0.9656 | 0.9647 |
| Typical | 0.70 ≤ Dice < 0.95 | 228 | 0.8784 | 0.8992 |
| Poor | Dice < 0.70 | 21 | 0.5013 | 0.5606 |

The tier boundaries are fixed constants applied to the validation
distribution; the examples inside each tier are then selected by the
metric, never by eye.

---

## 5. Empty-mask handling

The project's `segmentation_preprocessing` configuration defines
`min_positive_ratio: 0.005` and `max_positive_ratio: 0.95`; a ground-truth
mask outside that range is flagged invalid.

| Quantity | Value |
|---|---|
| Validation images with an **empty** ground-truth mask | **0** |
| Validation images with an **empty** prediction | **0** |
| Validation images whose ground-truth mask is **flagged invalid** | **5** (1.3 %) |
| — with an annotation covering > 95 % of the image | 2 (`ISIC_0011334`, `ISIC_0015229`) |
| — with an annotation covering < 0.5 % of the image | 3 (`ISIC_0013027`, `ISIC_0013196`, `ISIC_0013456`) |

### 5.1 How the metric functions behave at the extremes

`dice_coefficient` and `iou_coefficient` add a `smooth = 1e-7` term to the
denominator, so two empty masks score 1.0 rather than dividing by zero.
Two consequences follow, and both are visible in the results:

- An empty prediction against a non-empty annotation scores a Dice of
  **0.0** (the numerator is 0), not a NaN.
- An empty prediction against an empty annotation would score **1.0**.
  This case does not occur in this partition, because no validation
  ground-truth mask is empty.

The three near-empty annotations are the interesting cases. `ISIC_0013196`
has an annotation covering 0.30 % of the image, and the model predicts
**3.74×** that area: it finds the lesion completely (recall 1.00) but leaks
widely around it (precision 0.27). `ISIC_0013027` (0.48 % of the image)
receives the same treatment, though less severely. These two images are the
clearest examples in the partition of a **threshold-driven failure on very
small lesions**: at 224 × 224, a lesion occupying 0.3 % of the frame is
about 150 pixels in total, so a small absolute error in the boundary
becomes a large *relative* error.

---

## 6. Segmentation figures

All figures live in `reports/predefence_upgrade/unet_validation_evaluation/figures/`.

Each comparison figure has four columns per example: the original image, the
ground-truth mask, the predicted mask, and an overlay with the **predicted
boundary in red** and the **expert boundary in green**. The originals are
resized to the model's 224 × 224 grid so that the boundaries and the pixels
are aligned.

| Figure | Path | Contents |
|---|---|---|
| High-quality | `figures/fig_high_quality.png` | 6 examples, Dice ≥ 0.95 — the best-scoring validation images |
| Typical | `figures/fig_typical.png` | 5 examples whose Dice is closest to the partition median of 0.9297 |
| Poor | `figures/fig_poor.png` | the 6 **worst** validation images, in full, with their Dice and IoU |
| Worst-case detail | `figures/fig_worst_cases_detail.png` | the 8 worst images as overlay panels with the area ratio |
| **Summary** | `figures/fig_summary_metrics.png` | four panels: (a) Dice distribution, (b) Dice vs annotated lesion area, (c) Dice vs predicted/annotated area ratio, (d) Dice by lesion-size band |

### 6.1 Summary figure description

The summary figure is the one suitable for the thesis methodology/results
chapter. It is a 2 × 2 panel:

- **(a)** The per-image Dice histogram over 20 bins with the mean (0.889,
  dashed red) and median (0.930, dotted green) marked. The distribution is
  strongly left-skewed, with the bulk above 0.90 and a thin tail to the
  left.
- **(b)** Dice against the annotated lesion area, with the 0.70 line drawn.
  The scatter is a horizontal band, not a downward slope — there is no
  systematic degradation for small lesions.
- **(c)** Dice against the predicted/annotated area ratio, with the unity
  line drawn. Over-segmentation sits to the right, under-segmentation to
  the left.
- **(d)** Mean and median Dice per annotated-lesion-size band, with the
  sample count in each band label.

### 6.2 Example selection

| Figure | Selection rule | Ids |
|---|---|---|
| High-quality | the 6 highest Dice in the ≥ 0.95 tier | `ISIC_0000075`, `ISIC_0000044`, `ISIC_0000236`, `ISIC_0000232`, `ISIC_0014735`, `ISIC_0000145` |
| Typical | the 5 whose Dice is closest to the partition median (0.9297) | `ISIC_0008913`, `ISIC_0014475`, `ISIC_0012333`, `ISIC_0000299`, `ISIC_0014599` |
| Poor | the 6 **lowest** Dice in the < 0.70 tier | `ISIC_0013567`, `ISIC_0013321`, `ISIC_0011227`, `ISIC_0014423`, `ISIC_0013196`, `ISIC_0013191` |

The poor figure deliberately shows the six **worst** images rather than the
best of the poor tier, so the failure modes are visible rather than
softened. The high-quality figure is included for completeness and is
clearly labelled as the top tier.

### 6.3 Figure integrity

Each figure was checked programmatically after generation (23 checks, all
passed): each PNG decodes, has a plausible size, is not a blank canvas
(pixel standard deviation > 0.02), contains multiple distinct colours, and —
for the overlay figures — contains **both** red predicted-boundary pixels
and green expert-boundary pixels, proving that two distinct boundaries were
actually drawn rather than one.

---

## 7. Failure analysis

### 7.1 Over- versus under-segmentation

Using the area ratio (predicted area ÷ annotated area), with over-segmentation
at > 1.25 and under-segmentation at < 0.80:

| Category | Count | Fraction |
|---|---:|---:|
| Matched extent (0.80 – 1.25) | 288 | 74.0 % |
| Over-segmented (> 1.25) | 44 | 11.3 % |
| Under-segmented (< 0.80) | 57 | 14.7 % |

Across the whole partition, under-segmentation is somewhat more common than
over-segmentation. **Within the 21 poor cases the balance reverses**:
10 over-segmented, 11 under-segmented, and none of the poor cases has a
matched extent. In other words, a poor result is almost always an *extent*
error rather than a pure boundary-nudge error.

### 7.2 The three distinct failure signatures

Classifying each poor case by the relationship between precision and recall
isolates three mechanisms:

| Signature | Definition | Count | Mean Dice | Ids |
|---|---|---:|---:|---|
| **Partial detection (collapse)** | recall < 0.25, precision > 0.9 | 3 | 0.281 | `ISIC_0011227`, `ISIC_0013321`, `ISIC_0014423` |
| **Leakage (over-detection)** | recall > 0.95, precision < 0.5 | 8 | 0.560 | `ISIC_0000091`, `ISIC_0000323`, `ISIC_0011367`, `ISIC_0012391`, `ISIC_0012661`, `ISIC_0013196`, `ISIC_0013527`, `ISIC_0013573` |
| **Mis-localisation** | recall < 0.5 and precision < 0.5 | 1 | 0.047 | `ISIC_0013567` |

The remaining 9 poor cases are partial boundary mismatches that do not fit
these three cleanly.

**Partial detection** is the most severe: the model locks onto a small
sub-region of the lesion and stops. `ISIC_0013321` has an annotation
covering 53 % of the image and the model recovers only 11 % of it, with a
**precision of exactly 1.0** — everything it predicted was inside the
annotation, it simply found far too little. `ISIC_0011227` (35 % of the
image, 16 % recovered) and `ISIC_0014423` (10 %, 23 % recovered) behave the
same way.

**Leakage** is the most frequent mechanism: the model finds the lesion
completely (recall > 0.95) and then keeps going. `ISIC_0013196` predicts
**3.74×** the annotated area, `ISIC_0013527` 3.55×, `ISIC_0011367` 3.32×.
Two of the three have very small annotations (0.30 % and 0.54 % of the
image), which is the low-contrast/small-lesion signature.

**Mis-localisation** occurs once: `ISIC_0013567` (Dice 0.047) has both a
very low precision (0.062) and a very low recall (0.038) — the model
predicted a region that barely intersects the annotation. This is the
single worst image in the partition.

### 7.3 Boundary mismatch

| Quantity | Value |
|---|---|
| Mean boundary-error pixels per image | 2,093 |
| Median boundary-error pixels per image | 918 |
| Mean boundary error as a fraction of the image | **4.2 %** |

Boundary error is the count of pixels that are in exactly one of the
prediction and the annotation. At a median of 918 pixels (1.8 % of the
224 × 224 frame) and a mean of 2,093, the boundary is generally close; the
mean is inflated by the leakage cases, whose boundary error is large by
construction.

The error characterisation over the whole partition separates the cases
where only one of precision or recall is low:

| Character | Count | Fraction |
|---|---:|---:|
| Precision ≥ 0.75 and recall ≥ 0.75 | 304 | 78.1 % |
| Precision ≥ 0.75, recall < 0.75 (missed part of the lesion) | 45 | 11.6 % |
| Recall ≥ 0.75, precision < 0.75 (spilled outside the lesion) | 39 | 10.0 % |
| Both below 0.75 | 1 | 0.3 % |

So in roughly a fifth of the partition the model finds the right region but
gets the extent wrong, in either direction, and in exactly one image it
finds the wrong region altogether.

### 7.4 Lesion size

| Annotated area band | Count | Mean Dice | Median Dice | Mean IoU | Mean area ratio | Mean precision | Mean recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| < 5 % | 101 | 0.8809 | 0.9206 | 0.8036 | 1.139 | 0.861 | 0.929 |
| 5 – 10 % | 52 | 0.8903 | 0.9344 | 0.8158 | 1.097 | 0.891 | 0.919 |
| 10 – 20 % | 73 | 0.8833 | 0.9376 | 0.8086 | 1.050 | 0.899 | 0.905 |
| 20 – 40 % | 106 | 0.9013 | 0.9259 | 0.8326 | 0.955 | 0.942 | 0.887 |
| > 40 % | 57 | 0.8893 | 0.9488 | 0.8236 | 0.913 | 0.954 | 0.862 |

**The mean Dice is nearly flat across the size bands** (0.881 to 0.901), and
the Spearman correlation between the annotated area and the Dice is only
**0.14**. There is no systematic accuracy loss on small lesions.

What *does* change with size is the **direction** of the error. The area
ratio falls monotonically from 1.139 in the smallest band to 0.913 in the
largest, and precision rises from 0.861 to 0.954 while recall falls from
0.929 to 0.862. The model is therefore systematically **conservative on
large lesions** (it under-segments them) and slightly **generous on small
ones** (it over-segments them). That is the expected behaviour of a model
trained with a Dice loss, which is insensitive to the global background
pixels and tends to under-call uncertain borders.

### 7.5 Low-contrast lesions and artefact interference

These two patterns have to be assessed from measurable proxies, because the
dataset carries no clinical annotation of contrast or of hair. Two proxies
are available from the prediction itself:

- **Model confidence inside the true lesion** (the mean predicted
  probability over the annotated pixels). A low value means the model was
  not confident about the lesion itself.
- **Model confidence outside the true lesion** (the mean predicted
  probability over the background). A high value means the model was
  drawing outside the annotation.

| Proxy | Mean | Median | p05 |
|---|---:|---:|---:|
| Mean probability **inside** the lesion | 0.8838 | 0.9332 | 0.6220 |
| Mean probability **outside** the lesion | 0.0456 | 0.0226 | 0.0132 |

| Count | Value |
|---|---:|
| Images with mean in-lesion probability > 0.9 | 256 (65.8 %) |
| Images with mean in-lesion probability < 0.7 | 32 (8.2 %) |
| Images with mean outside-lesion probability < 0.1 | 352 (90.5 %) |
| Images with mean outside-lesion probability > 0.25 | 9 (2.3 %) |

The Pearson correlation between the in-lesion confidence and the Dice is
**0.700** (Spearman 0.349). The model's own uncertainty is therefore a
strong predictor of its accuracy, and the 9 images where it leaks
confidently outside the annotation are the 9 most likely to contain hair,
ruler markings or other surface artefacts that the network has mistaken
for lesion.

**Hair and artefact interference** cannot be separated from
low-contrast ambiguity using these proxies alone. Both produce the same
observable signature — low confidence in the lesion region and leakage into
the surrounding skin — and the dataset provides no annotation that would
distinguish them. Two of the leakage cases (`ISIC_0013196`,
`ISIC_0013527`) have annotations covering less than 0.6 % of the image,
which is consistent with the low-contrast reading; whether hair or a ruler
also contributed cannot be established from the available data.

**What can be stated:** the model's errors concentrate on a small tail of
images where it is itself uncertain, and those errors take the form of
leakage beyond a small lesion rather than a systematically wrong border.
**What cannot be stated:** that the model is clinically reliable, or that
any particular failure is attributable to hair, a ruler or a specific
contrast level. These results characterise agreement with expert
annotations on held-out ISIC 2018 images and nothing more.

---

## 8. Per-image metrics

`reports/predefence_upgrade/unet_validation_evaluation/per_image_metrics.csv`

One row per validation image (389 rows, no null values), with the columns:

| Column | Meaning |
|---|---|
| `index`, `image_id`, `image_path`, `mask_path` | identity of the sample |
| `dice`, `iou` | the two headline segmentation metrics |
| `pixel_accuracy`, `sensitivity`, `specificity` | the supporting pixel-level metrics |
| `pred_area_pixels`, `true_area_pixels`, `area_ratio` | predicted area, annotated area, and their ratio |
| `precision`, `recall` | the per-image precision and recall used in the failure analysis |
| `false_positive_pixels`, `false_negative_pixels`, `boundary_error_pixels` | the pixel-level error decomposition |
| `mean_probability_in_true`, `mean_probability_out_true` | the confidence proxies |
| `true_positive_ratio_of_image` | the annotated lesion area as a fraction of the frame |
| `flagged_invalid_mask` | the mask falls outside the project's valid positive-ratio range |
| `empty_prediction`, `empty_ground_truth` | the empty-mask flags |

The aggregate statistics are in `reports/predefence_upgrade/unet_validation_evaluation/summary.json`.

---

## 9. Output paths

All outputs are in a **new, separate directory**:
`reports/predefence_upgrade/unet_validation_evaluation/`. No training
checkpoint, no existing report and no split artifact was overwritten.

| Path | Type | Size |
|---|---|---:|
| `reports/predefence_upgrade/unet_validation_evaluation/per_image_metrics.csv` | per-image metrics | 205,390 B (389 rows) |
| `reports/predefence_upgrade/unet_validation_evaluation/summary.json` | aggregate statistics | 2,791 B |
| `reports/predefence_upgrade/unet_validation_evaluation/figures/fig_high_quality.png` | figure | 1,517,225 B |
| `reports/predefence_upgrade/unet_validation_evaluation/figures/fig_typical.png` | figure | 1,131,676 B |
| `reports/predefence_upgrade/unet_validation_evaluation/figures/fig_poor.png` | figure | 1,246,226 B |
| `reports/predefence_upgrade/unet_validation_evaluation/figures/fig_worst_cases_detail.png` | figure | 1,462,019 B |
| `reports/predefence_upgrade/unet_validation_evaluation/figures/fig_summary_metrics.png` | summary figure | 217,768 B |
| `reports/predefence_upgrade/unet_validation_evaluation_report.md` | this report | — |
| `scripts/evaluate_unet_validation.py` | the evaluation script (new) | — |

---

## 10. Final verification

### 10.1 Scope confirmations

| Statement | Verified |
|---|---|
| Only the **validation** partition was evaluated | ✅ — all 389 rows come from `split == "val"` in the approved split artifact; every image id is in the validation partition |
| The classification **holdout** was never accessed | ✅ — 0 rows reference a holdout path |
| The classification **test** split was never accessed | ✅ |
| Task 3 (classification) images were never accessed | ✅ — 0 rows reference a `Task3` path |
| **No training occurred** | ✅ — no optimiser, no backward pass, no scheduler; `model.eval()` + `torch.inference_mode()` throughout |
| No threshold or hyper-parameter was tuned | ✅ — the threshold is the project's constant 0.5; the metrics are the project's own functions |
| No dataset manifest or split was modified | ✅ — digests unchanged (§10.2) |
| No existing checkpoint was overwritten | ✅ — the U-Net checkpoints and all 12 legacy checkpoints are byte-identical |
| No new checkpoint was created | ✅ |

### 10.2 Protected artifacts — unchanged

| Artifact | SHA-256 | Status |
|---|---|---|
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | unchanged |
| `data/splits/internal_holdout_v1.csv` | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` | unchanged |
| `data/splits/segmentation_split_v1.csv` | `7b1d2218d525e5774c778dee885077f90b00af66348b1dc3e59af74a11870342` | unchanged |
| `runs/unet_20261111-234503/checkpoints/best.pth` | `541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935` | unchanged |
| `runs/unet_20261111-234503/checkpoints/last.pth` | `8d419d92ecf25488a7b2182050e0d8bc50bf9aee303e1cb714b114516b1ed574` | unchanged |
| All 12 legacy classifier checkpoints | see the training completion report §7.3 | byte-identical |

### 10.3 Repository checks

| Check | Result |
|---|---|
| Full test suite | **534 passed, 0 failed** (482.67 s) |
| `git diff --check` | **clean** — exit 0, no whitespace errors |
| Verification script | 36 / 36 checks passed |
| New files added | `scripts/evaluate_unet_validation.py`, `reports/predefence_upgrade/unet_validation_evaluation/`, this report |
| Files modified in the repository | none outside the new artefacts |

`git status --porcelain` reports exactly three untracked paths and nothing
else:

```
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation_report.md
?? skin-cancer-hybrid/scripts/evaluate_unet_validation.py
```

The 36 verification checks cover the scope confirmations in §10.1, the
protected artifacts in §10.2, the presence and non-emptiness of every output
in §9, and `git diff --check`.

### 10.4 One pre-existing test-hygiene defect found and reverted

Running the full test suite rewrites the **tracked** file
`reports/dataset_compatibility_report.json`. The change is a single line: the
`"root"` path of the HAM10000 entry, which the test rewrites from

```
C:\Users\HP\AppData\Local\Temp\pytest-of-HP\pytest-2\test_dataloaders_are_built0\ham10000
```

to the current pytest temporary directory (`pytest-3`, `pytest-8`, … depending
on how many times the suite has been run).

**Mechanism.** `data/pipeline.py::prepare_data` calls
`write_compatibility_report(report, Path(config.get("paths.reports_dir",
"reports")))` — it always writes into the repository's tracked `reports/`
directory. `tests/test_end_to_end.py::test_dataloaders_are_built` calls
`prepare_data(config, datasets=["ham10000"], raw_dir=tmp_path)`, so the
pytest temporary path is baked into a tracked file.

**This defect is pre-existing and is not caused by this evaluation.** The
previous session's own final-state record (`F:\Thesis\_FINAL_STATE.txt`,
line 13) already lists `M skin-cancer-hybrid/reports/dataset_compatibility_report.json`
as modified, long before this phase began. The file is rewritten by every
full test run, whether or not any U-Net work is happening.

**Action taken.** The file was restored to its committed state with
`git checkout --`, and `git diff --numstat` now reports no difference
against HEAD. This leaves the working tree clean, containing only the three
new artefacts of this phase.

**Not fixed here, deliberately.** The proper fix is to make the test write
into `tmp_path` rather than into the repository's `reports/` directory. That
is a change to `tests/test_end_to_end.py` and `data/pipeline.py` — outside
the scope of this evaluation-only phase, and it would alter project source
files that this phase was not authorised to touch. It is recorded here as a
known issue for the next authorised maintenance phase.

### 10.5 Note on the compatibility report's content

The restore removes only the pytest temporary path. The file's substantive
content — the class-space analysis, the notes and the class coverage — was
never modified by this phase, and the file matches HEAD byte-for-byte
(SHA-256 `aa1cacc7ce9f0d87c60e39779f8cade4dca14f1590c0319220909719b986e24c`).

---

## 11. Summary

The trained U-Net was evaluated on its 389-image validation partition. No
training took place; only the validation partition was read.

- **Mean Dice 0.8894**, **median Dice 0.9297**, **mean IoU 0.8170**, mean
  sensitivity 0.9017, mean specificity 0.9724.
- **86.6 %** of validation lesions reach Dice ≥ 0.80; **94.6 %** reach
  Dice ≥ 0.70. The distribution is strongly left-skewed with a thin failing
  tail of 21 images (5.4 %).
- The per-image mean (0.8894) and the training report's batch-level
  `val_dice` (0.8730) are **reconciled exactly** — the batch-level value is
  reconstructed from the per-image table to within 1.5 × 10⁻¹³. The two
  differ only because the training loop aggregates per batch of eight images
  while this report aggregates per image.
- **Five failure mechanisms** were separated: partial detection (3 images),
  leakage into the surrounding skin (8), mis-localisation (1), plus 9
  partial boundary mismatches. No poor case had a matched extent — the
  failures are extent errors, not boundary nudges.
- Accuracy is **flat across lesion-size bands** (Spearman correlation with
  annotated area only 0.14), but the *direction* of the error shifts with
  size: the model over-segments small lesions (area ratio 1.139 in the
  < 5 % band) and under-segments large ones (0.913 in the > 40 % band).
- The model's own confidence inside the lesion predicts its accuracy
  strongly (Pearson 0.700), which makes in-lesion uncertainty a usable
  signal for the hybrid pipeline's explainability stage.
- Five figures were produced, including a four-panel summary figure for the
  thesis and a figure of the six **worst** cases, so the failure modes are
  visible rather than hidden.

**No clinical claim is made.** These figures quantify agreement with the
ISIC 2018 Task 1 expert annotations on held-out images.

**Classifier training was not started and remains pending separate approval.**

---

*Report generated after the verification run. Supporting artefacts:
`per_image_metrics.csv`, `summary.json`, `figures/`, and the evaluation
script `scripts/evaluate_unet_validation.py`.*
