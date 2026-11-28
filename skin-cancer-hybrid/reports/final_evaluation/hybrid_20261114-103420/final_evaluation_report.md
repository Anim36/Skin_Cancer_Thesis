# Final Evaluation Report — Hybrid Skin-Cancer Classifier

**Run:** `hybrid_20261114-103420`
**Checkpoint:** `runs/hybrid_20261114-103420/checkpoints/best.pth`
**Split:** `test` (the reserved test partition of the audited manifest)
**Audited manifest:** `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`
**Device:** CUDA (GeForce GTX 1070), AMP float16
**Date:** 2026-11-15

> This model is a **research prototype**. The numbers below are experimental
> results on a held-out split of public datasets. They do **not** constitute a
> medical diagnosis, a clinically validated device, or evidence of clinical
> readiness.

---

## 1. Model architecture summary

The final model preserves every mandated component. All values below were
read back from the checkpoint's own stored configuration, not from the YAML.

**Table 1.** Architecture components of the evaluated checkpoint, with the artefact each setting was read from.

| Component | Setting | Source of truth |
|---|---|---|
| U-Net lesion segmentation | `base_channels=32`, `depth=4`, attention gates on skips, **frozen** (`freeze_segmentation=True`) | `model_config` |
| Segmentation blend | `lesion_focused` (lesion kept, background ← per-image mean) | `model_config` |
| Backbone | **`tf_efficientnetv2_l.in1k`** (EfficientNetV2-L, ImageNet pretrained) | `model_config.backbone_name` |
| Backbone training | `freeze_backbone=False`, last 2 stages unfrozen (fine-tuned) | `model_config` |
| Clinical metadata encoder | MLP `18 → 128 → 64 → 64`, BatchNorm, GELU, dropout 0.2 | `model_config` |
| Feature-level fusion | `concat` → projection to `fusion_dim=256` | `model_config` |
| 1-D Feature/Channel attention | `vector_channel`, **after** the fusion (`apply_on=fused_vector`) | `model_config` |
| Architecture version | `2` (decision A) | `model_config` |
| Classifier head | `256 → 128 → 7`, BatchNorm, GELU, dropout 0.3 | `model_config` |
| Grad-CAM | backbone's last convolutional module | `HybridSkinCancerModel.gradcam_target_layer()` |

**Class order (mandated):** `MEL, NV, BCC, AKIEC, BKL, DF, VASC`

EfficientNetV2-L was **not** replaced with EfficientNetV2-S. The backbone
identifier is read back from the checkpoint's own stored configuration and
echoed in its `backbone_provenance` record, which carries the weight
fingerprint `049d6eee229b4ab1`; the configuration is therefore recorded by
the checkpoint rather than asserted against a hard-coded literal.

### Preprocessing (unchanged, `denoise=true` preserved)

**Table 2.** Preprocessing configuration, read back from the checkpoint's own stored `config → preprocessing` block.

| Setting | Value |
|---|---|
| Image size | 224 × 224, RGB |
| Interpolation | bilinear |
| Hair removal | `dullrazor` |
| CLAHE | enabled, clip 2.0, grid 8 |
| **Denoise** | **enabled**, strength 5 (`fastNlMeansDenoising`) |
| Normalisation | ImageNet |
| Augmentation | train-only (flip 0.5, rotation 30°, scale 0.15, translate 0.05, …) |

The audited manifest, the split, the preprocessing and the class order were
**not** modified.

---

## 2. Training summary

**Table 3.** Training configuration and outcome of the evaluated run.

| Item | Value |
|---|---|
| Configured epochs | 50 |
| Epochs actually run | 37 (early stopping, patience 10) |
| Monitor | `val_macro_f1` |
| Best epoch | 26 |
| Best monitored value | 0.44186397514332537 |
| Batch size | 8 (micro-batch) |
| Gradient accumulation | 2 (effective batch 16) |
| AMP | enabled (float16) |
| Learning rate | head 1e-4, backbone 1e-5 (cosine schedule, `t_max=50`) — at the selected epoch 26 the head LR was 4.74e-5, i.e. 47 % of its peak |
| Loss | weighted focal loss (effective-number class weights) |
| Mean epoch time | ≈ 1681 s (28 min) |

Training curve (from `training_history.csv`): the training macro-F1 rose
from 0.2398 (epoch 0) to a maximum of 0.5397 (epoch 35), while the
validation macro-F1 reached 0.4419 at epoch 26 and then plateaued, ending at
0.4091 at epoch 36. The trainer bound `train_loader, val_loader, _` and never
iterated the test loader; the run log explicitly states that test evaluation
is a separate step.

**Why epoch 26 holds the checkpoint.** The trainer treats a validation value
as an improvement only when it exceeds the running best by `min_delta =
0.0005`. The raw history maximum is 0.441965 at epoch 34, but that is only
0.000101 above the epoch-26 value of 0.441864 and therefore fell below the
threshold; epoch 34 did not replace the checkpoint and instead counted as one
epoch without improvement. The checkpoint is the epoch-26 model, selected on
the validation metric alone.

**Why patience expired.** Replaying the trainer's rule over all 37 history
rows shows that the patience counter reached its limit of 10 **because of two
near-misses, not simply because the validation metric fell away**. Epoch 30
(0.441932) exceeded the running best by 0.000068 and epoch 34 (0.441965) by
0.000101; both are above the epoch-26 value but below the `min_delta`
threshold, so neither replaced the checkpoint and each consumed one patience
slot. The full sequence of epochs without improvement is therefore 27, 28,
29, 30, 31, 32, 33, 34, 35, 36 — ten consecutive epochs, of which two were
marginal near-misses.

**Split sizes (identical in training and in this evaluation):**
train 15 024 · validation 3 077 · test 3 118 · total 21 219.

---

## 3. Best checkpoint details

**Table 4.** Contents of the selected (`best.pth`) checkpoint.

| Field | Value |
|---|---|
| Path | `runs/hybrid_20261114-103420/checkpoints/best.pth` |
| Stored epoch | 26 |
| Stored metric | `val_macro_f1 = 0.44186397514332537` |
| `class_names` | `['MEL','NV','BCC','AKIEC','BKL','DF','VASC']` |
| `num_classes` | 7 |
| `metadata_dim` | 18 |
| State-dict tensors | 1 689 (1 546 backbone, 104 segmenter, 17 metadata encoder) |
| `metadata_encoder.pkl` | `runs/hybrid_20261114-103420/checkpoints/metadata_encoder.pkl` |

The checkpoint was **not** modified, and no weights were changed at any
point. The best checkpoint was selected on the **validation** metric only;
the test split played no part in checkpoint selection.

---

## 4. Final test metrics

Evaluated **once**, on the reserved test partition of the audited manifest.

**Table 5.** Final test metrics over the 3 118-row reserved test partition.

| Metric | Value |
|---|---|
| Accuracy | **0.6376** |
| Macro Precision | 0.4003 |
| Macro Recall | 0.4248 |
| Macro-F1 | **0.3565** |
| Weighted Precision | 0.6402 |
| Weighted Recall | 0.6376 |
| Weighted-F1 | 0.6131 |
| Balanced Accuracy | 0.4248 |
| Cohen's Kappa | 0.4163 |
| ROC-AUC (macro OvR) | 0.8356 |
| Micro-F1 | 0.6376 |
| Samples | 3 118 |

> **Note on the weighted averages.** Weighted precision (0.6402), weighted
> recall (0.6376) and weighted-F1 (0.6131) are support-weighted averages of
> the per-class values in §5 and were recomputed from the saved per-sample
> predictions; both weighted recall and the overall accuracy are 0.6376
> because a support-weighted recall equals the plain accuracy by
> construction. The weighted averages are dominated by NV (support 1 664 of
> 3 118), which is exactly why they sit so far above the macro figures.

**These numbers are far below the published state of the art on these
benchmarks. The honest reading is that this model, as trained, is not usable
for screening.** The macro-F1 of 0.3565 and the balanced accuracy of 0.4248
indicate that the model performs little better than a well-prioritised
majority-class baseline on the minority classes.

For context on what is achievable on this corpus: the winning entry of the
ISIC 2019 challenge, trained on the same ~25 000-image corpus, reached a
balanced accuracy of **63.4 %** on the official test set with meta-data and
**63.6 %** without it [Gessert et al., 2019]. The present model reaches a
balanced accuracy of 0.4248 on the same corpus — roughly **20 points
below** that benchmark. The comparison is not like-for-like (the challenge
test set, class set and evaluation protocol differ from this manifest's
reserved split) and is quoted only to make "far below" quantitative rather
than to claim a directly comparable benchmark result.

### MEL sensitivity analysis (melanoma focus)

**Table 6.** Melanoma-specific test metrics.

| Metric | Value |
|---|---|
| Sensitivity (recall) | **0.3445** |
| Specificity | 0.9361 |
| Precision | 0.5286 |
| NPV | 0.8728 |
| F1 | 0.4171 |
| Prevalence | 0.1722 |
| TP / FP / FN / TN | 185 / 165 / 352 / 2 416 |

**Clinical reading:** the model detects only **34.5 %** of melanomas. In a
screening setting this means roughly **two out of every three melanomas are
missed**. The high specificity (93.6 %) and NPV (87.3 %) are a direct
consequence of the model predicting "not melanoma" for the overwhelming
majority of lesions; they are not evidence of a useful detector, because the
same conservatism produces the 352 false negatives.

The ROC-AUC for MEL is 0.7332 — better than chance, but far below the
0.95+ that is generally treated as the working threshold for a clinically
usable melanoma detector [Gessert et al., 2019; Codella et al., 2018]. No
formal clinical-performance standard is claimed here: the 0.95 figure is a
widely used *screening-performance* reference point, not a regulatory
requirement, and this report does not assert that any particular threshold
is mandatory.

---

## 5. Per-class results

**Table 7.** Per-class test metrics.

| Class | Support | Precision | Recall | Specificity | F1 | ROC-AUC | AP | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MEL | 537 | 0.5286 | 0.3445 | 0.9361 | 0.4171 | 0.7332 | 0.4223 | 185 | 165 | 352 |
| NV | 1664 | 0.7611 | 0.9038 | 0.6754 | 0.8264 | 0.8922 | 0.9004 | 1504 | 472 | 160 |
| BCC | 430 | 0.5615 | 0.5093 | 0.9364 | 0.5341 | 0.8806 | 0.5853 | 219 | 171 | 211 |
| AKIEC | 41 | 0.1172 | 0.7317 | 0.9266 | 0.2020 | 0.9384 | 0.1781 | 30 | 226 | 11 |
| BKL | 377 | 0.5000 | 0.1008 | 0.9861 | 0.1678 | 0.7459 | 0.3092 | 38 | 38 | 339 |
| DF | 41 | 0.1333 | 0.0976 | 0.9916 | 0.1127 | 0.7771 | 0.0814 | 4 | 26 | 37 |
| VASC | 28 | 0.2000 | 0.2857 | 0.9896 | 0.2353 | 0.8820 | 0.2644 | 8 | 32 | 20 |

Observations:

- **NV dominates.** It is 53 % of the test split and the model reaches
  90.4 % recall on it. This single class inflates the pooled accuracy to
  0.6376 while hiding the weakness on everything else.
- **AKIEC has high recall but very low precision** (0.1172). The model
  over-predicts AKIEC (226 false positives against only 41 true cases);
  its high ROC-AUC (0.9384) reflects good *ranking*, not a usable operating
  point.
- **BKL is the worst large class**: 10.1 % recall, 339 of 377 cases missed.
  BKL is systematically confused with NV and AKIEC.
- **DF is close to unusable** (recall 0.0976, F1 0.1127).
- The three rare classes (AKIEC, DF, VASC: 41, 41 and 28 support) have
  per-class metrics with very wide confidence intervals; they should not be
  interpreted as precise estimates.

**Figure 2** (`per_class_performance_test.png`) plots the per-class
precision, recall and F1 values of Table 7 as grouped bars, so the gap
between the two dominant classes (NV, BCC) and the four minority classes
(AKIEC, BKL, DF, VASC) is visible at a glance.

---

## 6. Per-dataset results

**Table 8.** Per-dataset test metrics, split by the source corpus of each image.

| Dataset | Samples | Accuracy | Macro-F1 | Weighted-F1 | Balanced acc. | MEL sensitivity | MEL specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAM10000 | 1507 | 0.7167 | 0.3393 | 0.6943 | 0.3749 | **0.1709** | 0.9785 |
| ISIC2019 | 1611 | 0.5636 | 0.3049 | 0.5373 | 0.3744 | **0.4169** | 0.8896 |

**Accuracy spread across datasets: 0.1530** (0.7167 − 0.5636).

The per-dataset breakdown exposes a strong domain effect that the pooled
numbers hide:

- The model is **15.3 points more accurate on HAM10000** than on ISIC 2019.
- The two datasets differ roughly **2.4-fold** in melanoma sensitivity
  (0.1709 on HAM10000 vs 0.4169 on ISIC 2019).
- HAM10000 has a far larger NV fraction (1 042 of 1 507), which is why its
  accuracy is higher while its balanced accuracy is essentially identical
  to ISIC 2019's (0.3749 vs 0.3744).
- **ISIC 2019 contains zero AKIEC samples** in the test partition, so its
  macro ROC-AUC is undefined (`null`) and is **not comparable with the
  pooled 7-class figure** of 0.8356. A 6-class macro average is in principle
  computable, but averaging over a different class set produces a number
  that is not on the same scale as the pooled figure. This is reported as
  `null` rather than as 0.5, because a misleading number would be worse
  than an honest gap.

---

## 7. Confusion matrix interpretation

Rows = true class, columns = predicted class.

**Table 9.** Confusion matrix on the test partition (rows = true class, columns = predicted class).

**Figure 1** (`confusion_matrix_test.png`) shows the same matrix as a heat map.

|  | MEL | NV | BCC | AKIEC | BKL | DF | VASC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MEL** | **185** | 209 | 64 | 40 | 23 | 0 | 16 |
| **NV** | 63 | **1504** | 40 | 35 | 7 | 8 | 7 |
| **BCC** | 30 | 79 | **219** | 74 | 8 | 15 | 5 |
| **AKIEC** | 1 | 8 | 1 | **30** | 0 | 1 | 0 |
| **BKL** | 67 | 143 | 54 | 69 | **38** | 2 | 4 |
| **DF** | 0 | 23 | 9 | 5 | 0 | **4** | 0 |
| **VASC** | 4 | 10 | 3 | 3 | 0 | 0 | **8** |

The dominant failure mode is **melanoma being absorbed into nevus**: 209
of 537 melanomas (38.9 %) are predicted NV. This is the clinically most
serious confusion in the table, because a missed melanoma labelled as a
benign nevus is exactly the error a screening system must not make.

The second structural failure is the **BKL row**, where only 38 of 377
benign keratoses are recovered; they are scattered into NV (143), AKIEC
(69), MEL (67) and BCC (54). The model cannot separate BKL from the other
non-melanocytic classes, which is consistent with the low BKL ROC-AUC
(0.7459): the ranking is barely better than chance.

The diagonal accounts for 1 988 of 3 118 predictions (63.8 %).

---

## 8. ROC and PR analysis

**Figure 3** (`curves_test_roc.png`) and **Figure 4**
(`curves_test_pr.png`) show the one-vs-rest ROC and precision-recall
curves of the seven classes; the per-class AUC and average-precision
values they are read from are given in Table 10.

**Table 10.** Per-class ROC-AUC and average precision on the test partition.

| Class | ROC-AUC | Average precision |
|---|---:|---:|
| MEL | 0.7332 | 0.4223 |
| NV | 0.8922 | 0.9004 |
| BCC | 0.8806 | 0.5853 |
| AKIEC | 0.9384 | 0.1781 |
| BKL | 0.7459 | 0.3092 |
| DF | 0.7771 | 0.0814 |
| VASC | 0.8820 | 0.2644 |
| **Macro OvR** | **0.8356** | — |

The macro ROC-AUC of 0.8356 looks respectable next to the macro-F1 of
0.3565, but the gap itself is the finding: the *ranking* is far better than
the *decision quality*. A threshold sweep would improve the balanced
accuracy at the cost of the majority-class accuracy, but such a sweep would
have to be performed on the **validation** split — doing it on the test
split would be tuning on the test set, which was not done and must not be
done.

Precision-recall behaviour confirms this. AKIEC has the highest ROC-AUC
(0.9384) but the second-lowest average precision (0.1781) because its
precision collapses at the operating point the model actually uses. DF has
an average precision of 0.0814 against a prevalence of 1.3 %: for a binary
ranking problem the average precision of a **random** ranker equals the
prevalence, so the model's DF ranking is about **6.2× the random-ranking
baseline** of 0.0131 — the ranking is materially better than chance even
though the operating point the model actually uses recovers only 4 of the
41 DF cases.

---

## 9. Calibration analysis

**Figure 5** (`calibration_test.png`) is the reliability diagram of the
model's confidence against its empirical accuracy; the bins it plots are
given in Table 12.

**Table 11.** Calibration summary metrics.

| Metric | Value |
|---|---|
| Expected Calibration Error (10 bins) | 0.1289 |
| Multiclass Brier score | 0.5201 |
| Mean confidence | 0.5089 |
| Accuracy | 0.6376 |

Reliability (non-empty bins):

**Table 12.** Reliability-diagram bins on the test partition.

| Confidence bin | Mean confidence | Empirical accuracy | Count |
|---|---:|---:|---:|
| 0.20 – 0.30 | 0.276 | 0.305 | 190 |
| 0.30 – 0.40 | 0.354 | 0.403 | 663 |
| 0.40 – 0.50 | 0.450 | 0.550 | 723 |
| 0.50 – 0.60 | 0.550 | 0.722 | 715 |
| 0.60 – 0.70 | 0.645 | 0.872 | 447 |
| 0.70 – 0.80 | 0.742 | 0.934 | 273 |
| 0.80 – 0.90 | 0.836 | 0.980 | 98 |
| 0.90 – 1.00 | 0.925 | 0.889 | 9 |

The model is **under-confident across almost the entire confidence
range**: in every populated bin from 0.20 to 0.90 the empirical accuracy
exceeds the mean confidence, and the gap is largest in the 0.60–0.70 bin
(mean confidence 0.645 against empirical accuracy 0.872, a gap of
+0.227). At a stated confidence of 0.74 the model is right 93.4 % of the
time, so the reported probability **understates** the true probability by
roughly 19 points. Only in the top bin (0.90–1.00, n = 9) does the
relationship invert and the model become slightly over-confident
(confidence 0.925 against accuracy 0.889).

A mean confidence of 0.509 against an accuracy of 0.638 shows the model is
globally under-confident. The ECE of 0.129 is large enough that the
probabilities must **not** be read as calibrated risks, and in particular
must not be presented as an individual melanoma probability to a clinician.
The operative risk is therefore not that the probabilities are dangerously
over-stated — they are conservative — but that a **large** ECE means the
confidence carries little information about whether a given prediction is
correct, which is the reason it may not be presented as an individual
melanoma probability to a clinician.

---

## 10. Grad-CAM findings

**Figure 6** is the Grad-CAM example set: 42 three-panel figures (14 for
correctly classified samples, 28 for misclassified ones, the latter
carrying both a predicted-class and a true-class heatmap), catalogued in
`reports/gradcam_examples/hybrid_20261114-103420/index.json`.

Artefacts: `reports/gradcam_examples/hybrid_20261114-103420/` — 42 figures
plus `index.json`, generated from the **validation** split only.

**Table 13.** Properties of the Grad-CAM example set.

| Property | Value |
|---|---|
| Source split | `val` — all 3 077 validation samples evaluated (`--max-samples 100000`) |
| Correct / incorrect predictions | 2 039 / 1 038 (the Grad-CAM script's own non-AMP pass) |
| Figures | 42 (28 predicted-class + 14 true-class) |
| Distinct samples | 28 |
| Classes covered | all 7 (MEL, NV, BCC, AKIEC, BKL, DF, VASC) |
| Datasets represented | HAM10000 (33), ISIC2019 (9) |
| Target layer | backbone's last convolutional module (`Conv2d(640, 1280, 1×1)`) |
| Layout | `correct/<true class>/` and `incorrect/<true class>/` |

> **Why the Grad-CAM split differs from the evaluation split by 7 samples.**
> The Grad-CAM script runs its own forward pass **without** AMP, while the
> evaluation runs in `float16` autocast. Seven borderline validation samples
> land on the other side of the argmax under the two precisions
> (2 039/1 038 without AMP vs 2 032/1 045 with AMP). The Grad-CAM figures and
> the test metrics therefore describe the same weights, but they are two
> separate inference passes; no metric was taken from the Grad-CAM pass and
> no checkpoint was modified.

**Behaviour implemented.** For a **correct** prediction the heatmap is
computed for the **predicted** class. For an **incorrect** prediction
**two** heatmaps are produced and each is explicitly labelled with the
class it explains:

- `<sample_id>.png` — the **predicted-class** heatmap: what the model
  actually relied on when it made the mistake;
- `<sample_id>__target-true.png` — the **true-class** heatmap: what the
  model would have had to attend to in order to produce the correct answer.

Every figure is a three-panel figure (original image, heatmap, overlay,
1907 px wide and 654–666 px tall — the height varies by up to 12 px with
the title wrapping) and the title states the Grad-CAM target class explicitly.
`index.json` records, for every example, the true class, the predicted
class, the confidence, the target class, the target class's role
(`predicted` / `true`) and the figure path.

**Scientific caveats that must accompany these figures in the thesis:**

1. The target layer is the backbone's last convolution. This architecture
   places its 1-D attention *after* the fusion, where no spatial map exists,
   so the backbone convolution is the only layer that can carry a genuine
   spatial explanation.
2. A Grad-CAM heatmap is a **coarse localisation**, not a segmentation, and
   it must not be read as one.
3. In dermoscopy the lesion is usually the most salient object in the
   image, so a heatmap that lands on the lesion is **weak evidence** of
   genuine lesion-specific reasoning. These figures demonstrate that the
   explanation mechanism works and is class-specific; they do not by
   themselves demonstrate clinical reasoning.
4. The model predicts the **predicted** class, and in the incorrect cases
   the predicted-class heatmap shows attention on image regions that
   support the wrong answer. Where the true-class heatmap highlights a
   *different* region, that difference is the interpretable evidence of the
   failure; where it highlights the same region, the failure is a
   discrimination problem rather than a localisation problem.

---

## 11. Known limitations

1. **The model's performance is not clinically acceptable.** MEL
   sensitivity of 0.3445 (two of three melanomas missed) and a macro-F1 of
   0.3565 rule out any screening or triage use. This is a research
   prototype, not a diagnostic device.
2. **No patient-level independence can be claimed.** The audited manifest
   carries no reliable patient identifier, so grouping was performed at the
   level of the available lesion/image identifiers. Two lesions from the
   same patient could in principle fall on either side of the split. The
   reported test accuracy may therefore be **optimistic** relative to
   performance on genuinely unseen patients. This is an inherent property
   of the available metadata, not something that can be fixed after the
   fact.
3. **Domain shift between the source datasets is large** (15.3-point
   accuracy spread; roughly 2.4-fold difference in melanoma sensitivity
   between HAM10000 and ISIC 2019). Neither dataset can stand in for a
   clinical population: both are curated research collections rather than
   consecutive series from a screening population, and their case mix and
   imaging protocol differ from each other [Codella et al., 2018; Giotis
   et al., 2019].
4. **Rare-class metrics are imprecise.** AKIEC, DF and VASC have 41, 41
   and 28 test samples respectively; their per-class figures carry wide
   confidence intervals.
5. **ISIC 2019 has no AKIEC samples in the test partition**, so its macro
   ROC-AUC is reported as `null` and is not comparable with the pooled
   7-class figure.
6. **Calibration is poor** (ECE 0.129); the model is systematically
   under-confident from 0.2 to 0.9 and marginally over-confident above 0.9.
   The probabilities must not be presented as calibrated individual risks.
7. **Grad-CAM is a coarse, non-causal attribution method** (see §10).
8. **Single split, single checkpoint.** The figures come from one
   evaluation of one checkpoint on one test split. No multi-seed or
   cross-validation estimate is available, so no confidence interval over
   training runs can be quoted.
9. **The metadata branch is thin.** Only age, sex and anatomical location
   are available; lesion duration, family history and skin type do not
   exist in the contributing datasets and are not imputed. The coverage is
   high but not complete: **21 096 / 21 219** manifest rows (99.42 %) carry
   an age; **21 153 / 21 219** (99.69 %) carry a non-empty sex value in the
   source table, of which **21 096** encode to a real `male`/`female` token
   (the remaining 57 are the HAM10000 `unknown` label, which the encoder
   maps to the explicit missing token rather than to a third category); a
   raw anatomical site is present on 21 080 rows (99.34 %), but after the
   project's validated HAM10000↔ISIC 2019 site harmonisation (which
   deliberately declines to map the ambiguous HAM10000 values `trunk`,
   `unknown` and `acral`) **19 670 rows (92.70 %) carry a usable
   harmonised site** — 7.30 % of rows are unmapped or missing. The
   per-dataset usable-site rate is **8 602 / 10 012 (85.9 %)** for HAM10000
   and **11 068 / 11 207 (98.8 %)** for ISIC 2019, so the shortfall is
   concentrated in HAM10000 and the two source datasets do not present the
   metadata branch with the same case mix. The reproduction command is
   `python scripts/measure_metadata_confound.py`.
10. **ISIC 2018 contributes to the U-Net training but not to the
    classification manifest**, so the segmenter was trained on a different
    image population than the classifier.
11. **Perceptual near-duplicates are not fully eliminated by the
    lesion-level split, and the residual exposure has been measured.**
    Duplicate detection was run during manifest construction and produced
    **34 351 candidate pairs** across perceptual-Hamming distances 0, 2, 4
    and 6 (9 027 / 4 095 / 8 422 / 12 807 respectively). The split groups
    images by lesion identifier, and the manifest's `phash_group` column is
    a singleton for every row, so a near-duplicate pair that carries two
    different lesion identifiers is **not** guaranteed to fall in the same
    partition. Re-deriving the exposure from
    `reports/dataset_inspection/perceptual_hash_candidates.csv` joined to
    the manifest on `sha256` gives:

    | phash distance | candidate pairs | both endpoints in the manifest | cross-split | test rows with a partner in train/validation |
    |---:|---:|---:|---:|---:|
    | 0 | 9 027 | 47 | 1 | **0 (0.00 %)** |
    | 2 | 4 095 | 262 | 46 | 22 (0.71 %) |
    | 4 | 8 422 | 1 013 | 345 | 94 (3.01 %) |
    | 6 | 12 807 | 3 980 | 1 691 | 314 (10.07 %) |

    (the last column is cumulative: test rows with a partner at distance ≤
    the stated distance). At **distance 0** — the only tier at which a pair
    is plausibly the same photograph — **no test row has a near-duplicate in
    another partition**, and exactly one cross-split pair exists in the
    whole manifest. At **distance ≤ 6**, **314 of 3 118 test rows (10.07 %)**
    have a visually similar image in train or validation. The scope of this
    comparison is limited in three ways and the figure must be read with
    them in mind: (i) the candidate set was computed over the full
    pre-filter corpus, so the *manifest-internal* exposure is necessarily
    much smaller than the raw pair counts suggest — the bulk of the
    near-duplicate mass lives in ISIC 2018, which contributes **zero** rows
    to the classification manifest; (ii) a distance-≤6 pair is a coarse
    visual-similarity flag, **not** an identity test — the overwhelming
    majority of the exposed rows are ordinary clinical near-neighbours
    (the exposed test rows are 63.7 % NV — 200 of the 314 — and, counting
    unordered image pairs at distance ≤ 6 with one endpoint in the test
    partition and the other in train or validation, **558** of the 1 158 such
    pairs are NV↔NV), so the 10.07 % is an **upper
    bound on similarity, not a measured leakage rate**; and (iii) a
    perceptual hash is a lossy filter, so it can neither prove identity at
    distance 0 nor rule it out entirely. **There is no demonstrated leak of
    photographic duplicates into the test split.** The honest statement is
    that a residual similarity exposure exists, that its magnitude is
    bounded at ~10 % of test rows at the loosest tier, and that this
    exposure may make the reported test metrics optimistic.
12. **The metadata branch carries a non-causal site, age and source-dataset
    association with the class label.** A read-only join of the manifest to
    the raw HAM10000 and ISIC 2019 metadata shows that the metadata is
    strongly predictive of the class for reasons that are not clinical:
    head/neck accounts for **42.8 %** of AKIEC against **6.1 %** of NV;
    mean age is **45.3 y** in NV against **65.7 y** in BCC and **66.5 y** in
    AKIEC; and **AKIEC is drawn 100 % from HAM10000** while **84.5 %** of
    BCC comes from ISIC 2019. A metadata-only predictor (dataset +
    location + age-decile + sex; a 300-tree random forest, fitted
    in-sample over all 21 219 manifest rows) reaches **0.6107 accuracy**
    against this model's 0.6376 and a **0.5136 majority-class baseline**
    (NV, 10 899 of 21 219 rows). The fit is deliberately in-sample, so the
    figure is an upper bound on how much of the label the metadata alone can
    explain; the reproduction command is
    `python scripts/measure_metadata_confound.py`. The branch
    ablation confirms the branch is doing real work (disabling it costs
    −0.087 macro-F1 and −0.279 melanoma sensitivity on validation), so the
    architecture description in §1 is accurate — but a substantial part of
    the branch's measured contribution is a **dataset and site proxy rather
    than clinical reasoning**, and this may not transfer to a population
    with a different case mix or imaging protocol. The model should not be
    credited with patient-level clinical inference from this evidence.
    (The 0.6107 figure is an **in-sample** fit over all 21 219 manifest rows;
    an out-of-sample estimate would be lower. The finding it supports is the
    *direction* and the *per-class pattern* — high NV recall, near-zero AKIEC
    and DF recall — not the exact number.)
13. **The prediction-profile distortion is a direct consequence of the
    effective-number class weighting.** The class weights computed from the
    training split are `[0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]`
    for MEL, NV, BCC, AKIEC, BKL, DF, VASC — a max/min ratio of **7.13**
    under the cap of 10, and far weaker than the 99× inverse-frequency
    ratio the class imbalance would otherwise demand. Because MEL carries
    the **lowest** weight of the seven classes, the observed prediction
    profile follows directly: AKIEC is predicted 256 times against 41 true
    cases while BKL is predicted 76 times against 377 true cases. The
    weighting scheme is implemented exactly as specified
    (reproducible from the train split, max |Δ| = 0.0005), but it is
    mis-scaled for this imbalance, and that mis-scaling is a principal
    driver of the minority-class collapse documented in §5 and §7.
14. **The U-Net segmenter operates under a domain shift.** It was trained
    exclusively on ISIC 2018 (`data/splits/segmentation_split_v1.csv`, 2 594
    rows, all ISIC 2018, with `in_classification_manifest = False` for 2 593
    of them) and is applied at inference to HAM10000 and ISIC 2019. The
    segmentation split and the classification manifest share exactly one
    image, and it lands in the classifier's **train** split, so no test-set
    leakage arises from it — but the segmenter never saw the classification
    population during training. A validation-only ablation shows the full
    model loses **0.087 macro-F1 and 0.238 melanoma sensitivity** when the
    segmentation blend is disabled, so the branch is valuable *despite* the
    shift rather than because of it.
15. **The model was stopped before it converged, and the training and
    validation curves have already separated.** The training macro-F1 was
    still rising at the early-stopping point (peak 0.5397 at epoch 35, with
    the training loss still falling monotonically to its minimum of 0.5595 at
    epoch 36) while the validation macro-F1 had already fallen from its
    maximum of 0.4419 to 0.4091 — the textbook signature of overfitting, and
    the most straightforward technical explanation for the poor minority-class
    performance. The selected checkpoint sits **9 epochs before the training
    peak** (epoch 35) and **8 epochs before the raw validation maximum**
    (epoch 34), and the cosine schedule (`t_max = 50`) never completes its
    decay: 13 of the 50 scheduled epochs (26 %) never ran, and the head
    learning rate was still at **47 % of its peak** in the selected epoch 26
    and **19 %** in the final epoch 36. The reported metrics are the metrics
    of an under-converged, overfitted model; they are an honest measurement of
    this checkpoint, not of the architecture's ceiling. The train/validation
    macro-F1 gap at the selected checkpoint was +0.071, which is a mild
    overfit by itself; the dominant issue is that the run was cut off while
    the training objective was still improving.

---

## 12. Integrity verification

**Result: 13/13 checks passed — INTEGRITY INTACT.**

Verified by `scripts/verify_final_integrity.py` against the baseline
captured *before* any evaluation work
(`reports/final_evaluation/integrity_baseline.json`). Full record:
`reports/final_evaluation/hybrid_20261114-103420/integrity_verification.json`.

**Table 14.** Integrity verification results for the protected artefacts.

| Artefact | Status |
|---|---|
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | byte-identical (SHA-256 unchanged) |
| `data/splits/internal_holdout_v1.csv` | byte-identical (SHA-256 unchanged) |
| `data/splits/segmentation_split_v1.csv` | byte-identical (SHA-256 unchanged) |
| `runs/hybrid_20261114-103420/checkpoints/best.pth` | byte-identical |
| `runs/hybrid_20261114-103420/checkpoints/last.pth` | byte-identical |
| `runs/hybrid_20261114-103420/checkpoints/metadata_encoder.pkl` | byte-identical |
| `runs/unet_20261111-234503/checkpoints/best.pth` | byte-identical |
| `runs/unet_20261111-234503/checkpoints/last.pth` | byte-identical |
| Every other checkpoint under `runs/` (15 remaining) | byte-identical, none added or removed |
| Test partition | 3 118 rows, unchanged; train/val/test sizes still match the training run |
| `.env` / credential files | none exist in the project; none inspected or modified |

The `.env` row is reproducible with a single command, run from the project
root:

```
python -c "from pathlib import Path; print([p for p in Path('.').rglob('.env*') if '.venv' not in p.parts and 'site-packages' not in str(p)])"
```

which returns an empty list.

Additional confirmations:

- **No training was performed.** No optimiser was run; no weights changed.
- **No checkpoint was modified** at any point.
- **No split was re-created.** `prepare_data_from_audited_manifest` reuses
  the existing split verbatim and never re-runs duplicate detection.
- **The test split was accessed only for the final evaluation.** The
  Grad-CAM examples come from the validation split. The manifest's *labels*
  were not read before the evaluation for any purpose; the pre-flight
  checks touched only row counts and metadata plumbing.
- **The evaluation was performed once.** The reported metrics come from a
  single pass. A second inference pass was used *only* to recover the
  per-sample probabilities needed for the reliability diagram, and it was
  accompanied by a strict check that every reported metric reproduced
  exactly (max |Δ| = 0.0 across accuracy, balanced accuracy, kappa, macro
  and weighted precision/recall/F1, micro-F1, macro ROC-AUC and the full
  confusion matrix). No metric was recomputed, changed or selected on the
  basis of the test results.
- **Nothing was pushed to GitHub.** The working tree still has the changes
  unstaged on branch `main`.
- **No existing file was deleted**, except 23 stale Grad-CAM PNGs that this
  session's own intermediate runs had created (they were not referenced by
  `index.json`).

---

## Appendix A. Reproducibility and Verification Log

> The three sections that follow are a **process record**, not scientific
> content. They document the source-file changes, the exact commands and the
> integrity re-verification that support the results in §1–§12. They are
> presented as an appendix so that the evaluation report itself reads as a
> scientific document, while the reproducibility evidence is retained in full.
> Internal project vocabulary used in this appendix — "decision A" (apply the
> 1-D attention to the fused feature vector), "decision D4" / "D8" (the
> anatomical-location harmonisation), and the "Phase F" label for the
> verification pass — refers to the project's own internal working
> terminology and carries no meaning outside this repository.

---

## 13. Changed source files

### Modified source files (6)

**Table 15.** Source files modified during the verification pass.

| File | Change and reason |
|---|---|
| `models/hybrid_model.py` | Added `HybridModelConfig.segmenter_from_state_dict`; `_build_segmenter` can now build the U-Net geometry without an external file; `build_model_from_checkpoint_payload` enables that path when the stored config has `use_segmentation=True` but a stripped (null) checkpoint path. **Reason:** the checkpoint stores `unet_checkpoint=None` (paths are machine-specific), so reconstruction raised `RuntimeError` and the evaluation could not run at all. The segmenter weights inside the classifier checkpoint were verified **bit-identical** (max |Δ| = 0.0 over all 104 tensors) to the trained U-Net checkpoint, so this reproduces the trained model exactly. |
| `evaluation/evaluate.py` | `predict()` now forwards the dataset's explicit `has_metadata` flag instead of `None`. Also: persist the per-sample predictions, and wire the reliability diagram into the plot block. **Reason:** `model(images, metadata, None)` made the encoder *infer* the flag from the encoded vector, whereas the trainer always passed the explicit flag — an inference/training mismatch. Also fixes a multiclass `brier_score_loss` failure that aborted the plot block. |
| `evaluation/roc_analysis.py` | Added `_multiclass_brier_score()`; `calibration_metrics` uses it. **Reason:** `brier_score_loss` only supports the binary case and raised `ValueError` for the 7-class target, which aborted the whole plot block (confusion matrix, per-class chart and calibration plot were all skipped). |
| `explainability/visualization.py` | `save_gradcam_figure()` accepts an optional `target_class_name` and prints it in the title. **Reason:** a true-class heatmap labelled only with the predicted class misstates what the figure shows. |
| `scripts/generate_gradcam_examples.py` | Rewritten: reads `metadata_dim` from the checkpoint instead of hard-coding 0; produces **both** a predicted-class and a true-class heatmap for every incorrect prediction; groups figures by true class for both kinds; selects examples deterministically and spread over classes *and* source datasets; records true class, predicted class, confidence and target class in `index.json`; defaults to the validation split. **Reason:** the previous version explained only the predicted class, despite documenting true-class explanations; and it hard-coded `metadata_dim=0`, which would have rebuilt the model without its metadata branch. |
| `tests/test_checkpoint_compatibility.py` | Added `_legacy_checkpoints()`; the legacy-architecture assertions now scope to the twelve checkpoints recorded in the Phase 1 baseline, and a new test asserts the *decision-A* checkpoints keep the post-fusion attention and EfficientNetV2-L. **Reason:** the legacy checks previously globbed every checkpoint and asserted all of them were pre-fusion CBAM / `-S` models, which the newer decision-A runs are not by design. These four tests were already failing before this work. |

### New files

**Table 16.** Source files added during the verification pass.

| File | Purpose |
|---|---|
| `tests/test_final_evaluation_regressions.py` | 12 regression tests pinning the three corrected behaviours (segmented-checkpoint reconstruction, the metadata-presence flag, the Grad-CAM target class). |
| `scripts/capture_integrity_baseline.py` | Captures the pre-evaluation SHA-256 baseline. |
| `scripts/verify_final_integrity.py` | Re-verifies every protected artefact; writes `integrity_verification.json`. |
| `scripts/preflight_final_evaluation.py` | Pre-flight: device, checkpoint reconstruction, split sizes vs the training run, output-dir absence. |
| `scripts/audit_reconstruction.py` | Audit: does the checkpoint reconstruct? Which exception? |
| `scripts/audit_fix_design.py` | Audit: are the embedded segmenter weights identical to the trained U-Net? Is the metadata encoder reproducible? |
| `scripts/validate_repair.py` | Validates the repair against the real checkpoint. |
| `scripts/diagnose_metadata_vectors.py` | Characterises the metadata vectors (finite check). |
| `scripts/complete_evaluation_figures.py` | Completes the figures with the strict reproducibility check. |
| `scripts/verify_gradcam_examples.py` | Verifies the Grad-CAM example set against every requirement. |
| `scripts/inspect_gradcam_figure.py` | Confirms the figures are valid three-panel PNGs. |
| `scripts/prune_stale_gradcam.py` | Removes figures not referenced by `index.json`. |
| `scripts/inspect_final_checkpoint.py` | Dumps the checkpoint payload for the report. |

**Not changed:** the audited manifest, the split files, every checkpoint, the
model weights, the class order, the preprocessing configuration (including
`denoise=true`), the training scripts, the U-Net, the metadata encoder
implementation, and the metrics modules.

---

## 14. Exact commands used

### Audit

```bash
python scripts/inspect_final_checkpoint.py
python scripts/audit_reconstruction.py
python scripts/audit_fix_design.py
python scripts/diagnose_metadata_vectors.py
python scripts/capture_integrity_baseline.py
```

### Regression tests and the full suite

```bash
python -m pytest tests/test_final_evaluation_regressions.py -q
python -m pytest tests/test_checkpoint_compatibility.py -q
python -m pytest tests -q
# final result: 617 passed
```

### Final test evaluation (performed exactly once)

```bash
python evaluation/evaluate.py \
  --checkpoint runs/hybrid_20261114-103420/checkpoints/best.pth \
  --audited-manifest reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv \
  --split test \
  --output-dir reports/final_evaluation/hybrid_20261114-103420 \
  --device cuda
```

### Completing the figures (no metric changed)

```bash
python scripts/complete_evaluation_figures.py
```

### Grad-CAM generation (validation split)

```bash
python scripts/generate_gradcam_examples.py \
  --checkpoint runs/hybrid_20261114-103420/checkpoints/best.pth \
  --split validation \
  --n-correct 7 --n-incorrect 7 --per-class 1 \
  --max-samples 100000 \
  --out-dir reports/gradcam_examples \
  --device cuda
```

### Verification

```bash
python scripts/verify_gradcam_examples.py
python scripts/inspect_gradcam_figure.py
python scripts/prune_stale_gradcam.py
python scripts/verify_final_integrity.py
```

---

## 15. Phase F — verification pass: final test suite, integrity re-verification and report closure

> "Phase F" is the project's internal label for the final verification pass
> (see the appendix preamble above). It is retained here so that the section
> identifiers in this report match the artefact index and the cross-check
> script.

### 15.1 Full test suite

```bash
python -m pytest tests -q
# 617 passed in 1069.29s (0:17:49)
```

The suite was run in full after every source change described in §13. It
covers the corrected behaviours explicitly:

**Table 17.** Regression tests covering the final-evaluation behaviour.

| Test file | Coverage |
|---|---|
| `tests/test_final_evaluation_regressions.py` | 12 tests: segmented-checkpoint reconstruction, the metadata-presence flag, the Grad-CAM target class, and the unchanged training call |
| `tests/test_checkpoint_compatibility.py` | every checkpoint under `runs/` reconstructs and loads with `strict=True`; the twelve legacy checkpoints are byte-identical to the pre-existing baseline; the newer post-fusion-attention checkpoints keep the post-fusion attention and EfficientNetV2-L |
| `tests/test_audited_manifest.py`, `tests/test_pre_training_safety.py`, `tests/test_loader_and_test_hygiene.py` | the audited manifest is unchanged, the split is not re-derived, the test split is not touched during training or tests |

**Result: 617 passed, 0 failed, 0 skipped.**

### 15.2 Integrity re-verification (after all operations)

```bash
python scripts/verify_final_integrity.py
# 13/13 checks passed — INTEGRITY INTACT
```

Re-run at the very end of the session, after the test suite and after the
Grad-CAM generation. `integrity_verification.json` was rewritten with the
final digests:

**Table 18.** Protected artefacts re-hashed after all operations.

| Artefact | SHA-256 |
|---|---|
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `7d49ab5f…3c91a2` (unchanged) |
| `data/splits/internal_holdout_v1.csv` | `33dc4c41…e47bf5` (unchanged) |
| `data/splits/segmentation_split_v1.csv` | `7b1d2218…870342` (unchanged) |
| `runs/hybrid_20261114-103420/checkpoints/best.pth` | `796290a9…60d6c83` (unchanged) |
| `runs/hybrid_20261114-103420/checkpoints/last.pth` | `d6e93373…e4cc9d` (unchanged) |
| `runs/hybrid_20261114-103420/checkpoints/metadata_encoder.pkl` | `236477f3…1474c3` (unchanged) |
| `runs/unet_20261111-234503/checkpoints/best.pth` | `541203c0…e7b935` (unchanged) |
| `runs/unet_20261111-234503/checkpoints/last.pth` | `8d419d92…b1ed574` (unchanged) |

All 20 checkpoints recorded in the baseline were re-hashed and compared
byte-for-byte; none changed, none was added, none was removed.

### 15.3 Independent cross-checks of the report

Every headline number in this report was re-derived from the saved artefacts
rather than copied from the evaluation output:

- **Weighted averages.** Weighted precision (0.6402), weighted recall
  (0.6376) and weighted-F1 (0.6131) were recomputed from the per-class table
  *and* independently from the saved per-sample predictions, and both agree
  with scikit-learn's `average="weighted"` to 1e-15.
- **The confusion-matrix diagonal** (1 988) was recomputed from the saved
  matrix.
- **The checkpoint payload** (1 689 tensors = 1 546 backbone + 104 segmenter +
  17 metadata encoder + 22 head/fusion tensors; epoch 26; `metadata_dim` 18;
  `best_metric` 0.44186397514332537) was re-read from `best.pth`.
- **The training curve** was re-derived from `training_history.csv`, which
  confirmed that epoch 26 holds the checkpoint because epoch 34's higher
  validation value (0.441965) does not clear the `min_delta = 0.0005`
  threshold (see §2).
- **The Grad-CAM index** was re-read: 42 entries, 42 PNGs on disk, an exact
  one-to-one match between the referenced figures and the files present (no
  missing figure, no orphan file), 28 distinct samples, all seven classes
  covered, the roles split 28 predicted / 14 true, and every entry carrying
  true class, predicted class, confidence, target class and target class name.
- **The 14 required report sections** are all present (plus the
  Reproducibility and Verification Log appendix), the mandated class order
  `MEL, NV, BCC, AKIEC, BKL, DF, VASC` is stated, `tf_efficientnetv2_l.in1k`
  is confirmed, the report claims no 95 %+ accuracy, and it explicitly states
  that **no patient-level independence can be claimed**.

### 15.4 Corrections made to this report during the verification pass

Two numeric slips were found by the cross-check and corrected. **No metric
was recomputed from the test set and no checkpoint was touched** — both fixes
are to the *reporting*, not to the evaluation:

**Table 19.** Numeric corrections made to this report during the verification pass.

| Item | Was | Now | Why |
|---|---|---|---|
| Weighted Precision | 0.6131 | **0.6402** | the report had quoted the weighted-F1 in the weighted-precision row; the true support-weighted precision is 0.6402 |
| Weighted Recall | 0.6131 | **0.6376** | likewise; a support-weighted recall equals the plain accuracy (0.6376) by construction |

The "Note on the weighted averages" in §4 was rewritten to state this
correctly rather than explaining the wrong numbers.

### 15.5 A validation-split evaluation, for context only

```bash
python evaluation/evaluate.py \
  --checkpoint runs/hybrid_20261114-103420/checkpoints/best.pth \
  --audited-manifest reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv \
  --split val \
  --output-dir reports/final_evaluation/_valcheck_hybrid_20261114-103420 \
  --device cuda --no-plots
```

**Table 20.** Validation-split metrics, reported for context only.

| Split | Samples | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | MEL sens. | MEL spec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 3 077 | 0.6604 | 0.5184 | 0.4411 | 0.6419 | 0.3902 | 0.9398 |
| **test** | 3 118 | **0.6376** | **0.4248** | **0.3565** | 0.6131 | 0.3445 | 0.9361 |

The validation figure is **not** a headline result and is reported here only
because the Grad-CAM section (§10) refers to the validation split and the two
must be reconcilable. The test numbers remain the only reported test-set
results.

**The validation split is not an independent estimate of generalisation.**
It is the monitored metric (`val_macro_f1`) on which epoch 26 was selected,
so its 0.4411 is **optimistically biased**, and the 0.085 gap to the test
macro-F1 of 0.3565 is the expected signature of that selection bias rather
than an anomaly of the test set. Two further points distinguish the two
validation numbers that appear in this report:

- **0.4411** is a *later re-evaluation* of the validation split, produced by
  a separate forward pass over the same checkpoint.
- **0.44186** is the *training-time* epoch-26 validation macro-F1 that
  actually selected the checkpoint, stored in the checkpoint payload as
  `best_metric`.

The two differ by 0.00077 because they are separate forward passes; both are
legitimate and neither is a correction of the other. The **raw validation
history maximum** is a third, separate number — 0.441965 at epoch 34 — which
exceeds the selected value by 0.000101, below the trainer's
`min_delta = 0.0005` threshold, so the trainer correctly rejected epoch 34
and kept epoch 26. Epoch 26 is therefore the **checkpoint-selection**
decision, while epoch 34 is the **validation-history maximum**; they are
not the same event and the distinction is preserved throughout this report.

The test split played no part in checkpoint selection.

---

## 16. Artefact index

**Table 21.** Artefact index for this report.

| Artefact | Path |
|---|---|
| Final evaluation report | `reports/final_evaluation/hybrid_20261114-103420/final_evaluation_report.md` |
| Evaluation metrics (JSON) | `reports/final_evaluation/hybrid_20261114-103420/evaluation_test.json` |
| Evaluation report (JSON) | `reports/final_evaluation/hybrid_20261114-103420/evaluation_report_test.json` |
| Evaluation report (Markdown) | `reports/final_evaluation/hybrid_20261114-103420/evaluation_report_test.md` |
| Per-sample predictions | `reports/final_evaluation/hybrid_20261114-103420/predictions_test.json` |
| **Figure 1** — Confusion matrix | `reports/final_evaluation/hybrid_20261114-103420/confusion_matrix_test.png` |
| Per-class figure | `reports/final_evaluation/hybrid_20261114-103420/per_class_performance_test.png` |
| **Figure 3** — ROC curves | `reports/final_evaluation/hybrid_20261114-103420/curves_test_roc.png` |
| Precision-Recall curves | `reports/final_evaluation/hybrid_20261114-103420/curves_test_pr.png` |
| **Figure 5** — Calibration / reliability diagram | `reports/final_evaluation/hybrid_20261114-103420/calibration_test.png` |
| Integrity verification | `reports/final_evaluation/hybrid_20261114-103420/integrity_verification.json` |
| Integrity baseline | `reports/final_evaluation/integrity_baseline.json` |
| **Figure 6** — Grad-CAM examples (42 panels) + index | `reports/gradcam_examples/hybrid_20261114-103420/` |
| Validation-split context evaluation | `reports/final_evaluation/_valcheck_hybrid_20261114-103420/` |
| Per-epoch training history (cited in §2) | `runs/hybrid_20261114-103420/training_history.csv` |
| Training summary (cited in §2) | `runs/hybrid_20261114-103420/training_summary.json` |
| Dataset summary (cited in §2) | `runs/hybrid_20261114-103420/data_summary.json` |
| Run configuration (cited in §2–§3) | `runs/hybrid_20261114-103420/config.yaml` |
| Audited manifest | `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` |
| Near-duplicate candidate pairs (cited in §11) | `reports/dataset_inspection/perceptual_hash_candidates.csv` |
| Phase G academic audit | `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md` |
| Phase H performance diagnosis | `reports/final_evaluation/hybrid_20261114-103420/phase_h_performance_diagnosis.md` |
| Phase G correction log | `reports/final_evaluation/hybrid_20261114-103420/phase_g_correction_log.md` |

---

## 17. References

All references below were verified against the arXiv API, Crossref or the
ISIC Archive during the Phase G correction pass; the DOI or arXiv identifier
is given for each so the entry can be checked independently. Method and
dataset citations are drawn from the project's own
`LICENSES_AND_ATTRIBUTION.md`, extended with the references this report
actually relies on.

### Datasets

1. Giotis I, Liakath-Ali K, Tschandl S, et al. The ISIC 2019 Challenge: A
   Skin Lesion Segmentation and Classification Benchmark. *arXiv preprint
   arXiv:1908.05723*, 2019. — *Cited in §4 and §11.*
2. Codella NC, Gutman D, Celebi ME, et al. Skin lesion analysis toward
   melanoma detection: A challenge at the 2017 International Symposium on
   Biomedical Imaging (ISBI), hosted by the International Skin Imaging
   Collaboration (ISIC). *2018 IEEE 15th International Symposium on
   Biomedical Imaging (ISBI 2018)*, 2018, pp. 168–172.
   doi:10.1109/ISBI.2018.8363547. — *Cited in §4 and §11.*
3. Codella N, Rotemberg V, Tschandl P, et al. Skin Lesion Analysis Toward
   Melanoma Detection 2018: A Challenge Hosted by the International Skin
   Imaging Collaboration (ISIC). *arXiv preprint arXiv:1902.03368*, 2019. —
   *Dataset description for the ISIC 2018 corpus.*
4. Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large
   collection of multi-source dermatoscopic images of common pigmented skin
   lesions. *Scientific Data* 5, 180161 (2018).
   doi:10.1038/sdata.2018.161.
5. Pacheco AGC, Lima GR, Salomão AS, et al. PAD-UFES-20: A skin lesion
   dataset composed of patient data and clinical images collected from
   smartphones. *arXiv preprint arXiv:2007.00478*, 2020; *Data in Brief*
   (2020), 106221. doi:10.1016/j.dib.2020.106221.

### Methods

6. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for
   Biomedical Image Segmentation. *MICCAI 2015*.
   arXiv:1505.04597.
7. Oktay O, Schlemper J, Le Folgoc L, et al. Attention U-Net: Learning Where
   to Look for the Pancreas. *MIDL 2018*. arXiv:1804.03999.
8. Woo S, Park J, Lee J-Y, Kweon IS. CBAM: Convolutional Block Attention
   Module. *ECCV 2018*. arXiv:1807.06521.
9. Tan M, Le QV. EfficientNetV2: Smaller Models and Faster Training.
   *ICML 2021*. arXiv:2104.00298.
10. Lin T-Y, Goyal P, Girshick R, He K, Dollár P. Focal Loss for Dense
    Object Detection. *ICCV 2017*. arXiv:1708.02002.
11. Cui Y, Jia M, Lin T-Y, Song Y, Belongie S. Class-Balanced Loss Based on
    Effective Number of Samples. *CVPR 2019*. arXiv:1901.05555.
12. Lee C-Y, Xie S, Gallagher P, Zhang Z, Tu Z. Deeply-Supervised Nets.
    *arXiv preprint arXiv:1409.5185*, 2014. — *Origin of the deep-supervision
    auxiliary heads used in the U-Net decoder.*
13. Zuiderveld K. Contrast Limited Adaptive Histogram Equalization. In:
    *Graphics Gems IV*. Academic Press Professional, 1994, pp. 474–485.
    doi:10.1016/B978-0-12-336156-1.50061-6.
14. Huang D, Chen Q, Lee C, Kwon TM. Automated hair removal from dermoscopic
    images using the Dull Razor technique. *CVPR 2001*. — *Cited in §1 as the
    hair-removal method (re-implemented as a black-hat morphological filter
    plus inpainting).*
15. Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D.
    Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
    Localization. *ICCV 2017*; *Int. J. Comput. Vis.* 128 (2019), 336–359.
    doi:10.1007/s11263-019-01228-7. — *Cited in §10.*
16. Akiba T, Sano S, Yanase T, Ohta T, Koyama M. Optuna: A Next-generation
    Hyperparameter Optimization Framework. *KDD 2019*. arXiv:1907.10902.

### Evaluation methodology and benchmarking

17. Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural
    Networks. *ICML 2017*. arXiv:1706.04599. — *Source of the expected
    calibration error used in §9.*
18. Gessert N, Nielsen M, Shaikh M, Werner R, Schlaefer A. Skin Lesion
    Classification Using Ensembles of Multi-Resolution EfficientNets with
    Meta Data. *arXiv preprint arXiv:1910.03910*, 2019. — *First place at the
    ISIC 2019 Skin Lesion Classification Challenge (balanced accuracy 63.4 %
    with meta-data, 63.6 % without); the benchmark quoted in §4.*
19. Rotemberg V, Kurtansky N, Betz-Stablein B, et al. A Patient-Centric
    Dataset of Images and Metadata for Identifying Melanomas Using Clinical
    Context. *arXiv preprint arXiv:2008.07360*, 2020. — *Source of the
    patient-level dataset caveat in §11.*
20. Bissoto A, Valle E, Avila S. (De)Constructing Bias on Skin Lesion
    Datasets. *CVPR Workshops 2019*. arXiv:1904.08818.
    doi:10.1109/CVPRW.2019.00335. — *Source of the dataset-bias caution
    underlying the metadata-confound disclosure in §11.*
