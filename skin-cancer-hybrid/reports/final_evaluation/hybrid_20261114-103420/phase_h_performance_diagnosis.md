# Phase H — Model Performance Diagnosis

**Run audited:** `hybrid_20261114-103420`
**Checkpoint:** `runs/hybrid_20261114-103420/checkpoints/best.pth` (epoch 26)
**Audited manifest:** `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`
**Date:** 2026-11-16
**Companion document:** `phase_g_academic_audit.md`

> **This is a diagnostic document.** No training was performed, no final test
> evaluation was re-run, no checkpoint was modified, no split was re-created and
> no architecture change was made. Every number below was recomputed from
> artefacts already on disk (`predictions_test.json`,
> `predictions_val.json`, `training_history.csv`, `train_hybrid.log`,
> `best.pth`, the audited manifest and the raw metadata CSVs) or measured with
> a read-only forward pass over the **validation** split.
>
> The **test split was read once**, from the saved `predictions_test.json`, and
> only to cross-check the report's headline figures. No decision in this
> document was taken on the basis of a test metric, and no threshold,
> hyper-parameter or operating point in this document was selected using test
> data.

---

## 1. Executive summary

The model is **not** failing because of one broken component. The branch
ablation (§5) shows that **every** branch in the hybrid is load-bearing:
removing segmentation costs −0.087 macro-F1, removing metadata costs −0.087,
and removing both costs −0.225. The architecture is wired correctly and is
doing real work.

The performance ceiling is instead explained by a combination of three
factors, in descending order of measured impact:

| # | Root cause | Measured evidence | Impact |
|---|---|---|---|
| 1 | **The effective-number class weighting is far too weak for this imbalance** | The weighting scheme yields weight 0.857 for MEL against 5.766 for DF — the ratio (7.1×) is **smaller than the inverse frequency ratio** (99×), and it actively *down-weights* MEL relative to NV | Directly causes MEL→NV collapse (38.9 % of melanomas) and BKL under-prediction (0.20× predicted/true ratio) |
| 2 | **No class-balanced sampling; the sampler is plain `shuffle=True`** | `data/pipeline.py:1023` — `shuffle=is_train and shuffle_train`, no `WeightedRandomSampler` anywhere in the codebase | Every epoch sees 51 % NV; the minority classes are seen ~100× less often |
| 3 | **The task is genuinely hard at this resolution and the decision rule is miscalibrated for a balanced objective** | Ranking is far better than decisions: macro AUC 0.8356 vs macro-F1 0.3565; on validation the best achievable per-class F1 is far above the argmax F1 for 5 of 7 classes | The model *can* rank BKL/DF/VASC better than it currently decides |

A fourth factor — **the model is simultaneously under-fitted and
over-fitted** — was tested and **rejected** as the primary explanation
(§4.2): the training/validation macro-F1 gap is only +0.071 at the selected
checkpoint and the validation loss minimum (epoch 24) is *near* the selected
checkpoint (epoch 26). This is not a run that diverged or collapsed.

A fifth finding is a **hard constraint on the achievable ceiling**: the
metadata branch carries a strong, non-causal confound between anatomical site
and class (§6), and this must be disclosed regardless of how the model is
tuned.

---

## 2. A. Class imbalance

### 2.1 Distribution

| Class | Train | % of train | Validation | Test | Test % | Train:test ratio |
|---|---:|---:|---:|---:|---:|---:|
| MEL | 2 873 | 19.12 % | 551 | 537 | 17.22 % | 5.35× |
| NV | 7 650 | 50.92 % | 1 585 | 1 664 | 53.37 % | 4.60× |
| BCC | 2 406 | 16.01 % | 480 | 430 | 13.79 % | 5.60× |
| AKIEC | 230 | 1.53 % | 56 | 41 | 1.31 % | 5.61× |
| BKL | 1 519 | 10.11 % | 328 | 377 | 12.09 % | 4.03× |
| DF | 151 | 1.01 % | 47 | 41 | 1.31 % | 3.68× |
| VASC | 195 | 1.30 % | 30 | 28 | 0.90 % | 6.96× |
| **Total** | **15 024** | | **3 077** | **3 118** | | |

The three splits are **proportionally stratified** (train/test class shares
agree to within 2 percentage points for every class), so the low Macro-F1 is
**not** a split-composition artefact. This is a properly constructed split.

### 2.2 The class-weighting scheme is the key finding

The run log records:

```
loss=weighted_focal gamma=2.0 | class weights (from train split):
[0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]
```

Reproduced exactly from `models/losses.py::compute_class_weights` with
`strategy="effective_number", beta=0.999, cap=10.0, normalize=True`
(max |Δ| = 0.000494 against the logged values).

| Class | n (train) | Weight | w·n | Share of weighted loss mass |
|---|---:|---:|---:|---:|
| MEL | 2 873 | 0.8568 | 2 462 | 0.9 % |
| NV | 7 650 | 0.8089 | 6 188 | 2.3 % |
| BCC | 2 406 | 0.8885 | 2 138 | 0.8 % |
| AKIEC | 230 | 3.9331 | 905 | 0.3 % |
| BKL | 1 519 | 1.0349 | 1 572 | 0.6 % |
| DF | 151 | 5.7659 | 871 | 0.3 % |
| VASC | 195 | 4.5614 | 890 | 0.3 % |

**The weighting is much weaker than its name implies, and it is weaker than
the imbalance it is meant to correct.** The effective-number scheme
`w_i = (1−β)/(1−β^n_i)` with β = 0.999 is famously *mild*: with β this close
to 1, the weights barely depart from 1. The realised max/min ratio is
**7.13×** (DF 5.766 ÷ NV 0.809), whereas the inverse-frequency ratio is
**99.4×** (NV 7 650 ÷ DF 151) and the *worst-case* pair relevant to melanoma is
**2.66×** (NV 7 650 ÷ MEL 2 873).

The consequence is visible in the trained model itself. Recomputed from the
saved test predictions:

| Class | True n | Predicted n | Predicted/True |
|---|---:|---:|---:|
| MEL | 537 | 350 | **0.65** |
| NV | 1 664 | 1 976 | 1.19 |
| BCC | 430 | 390 | 0.91 |
| AKIEC | 41 | 256 | **6.24** |
| BKL | 377 | 76 | **0.20** |
| DF | 41 | 30 | 0.73 |
| VASC | 28 | 40 | 1.43 |

**MEL is under-predicted by 35 % relative to its true prevalence** despite
being the second-largest training class and the clinically critical one.
**BKL is under-predicted by 80 %.** The rare classes (AKIEC ×6.24, DF, VASC)
are over-predicted, which is the *opposite* of what the weighting was
supposed to achieve, because the focal term's `(1−p_t)^γ` down-weighting of
easy examples already suppresses them and the class weight then pushes them
back up.

Note the BKL anomaly is **not** explained by weighting: BKL's weight (1.035)
is close to 1 and its training count (1 519) is substantial. BKL is
under-predicted because the model does not *recognise* it (see §3.3), not
because it was starved of loss weight.

### 2.3 Sampler configuration

`data/pipeline.py::build_dataloaders` builds the training loader as:

```python
DataLoader(..., shuffle=is_train and shuffle_train, ...)
```

There is **no `WeightedRandomSampler`, no `RandomSampler` with class
weights and no class-balanced batch sampler anywhere in the codebase**
(verified by search across `data/` and `training/`). Every epoch therefore
sees the natural class distribution: 51 % NV, 1 % DF. Over the 37 epochs
actually run, DF was seen 151 × 37 ≈ 5 587 times and VASC 195 × 37 ≈ 7 215
times, against NV 283 050 times.

### 2.4 Does class imbalance plausibly explain the low Macro-F1?

**Yes — it is the primary explanation, but it is an *incomplete* explanation
that interacts with §3.** The evidence:

1. MEL recall 0.3445 against a 0.1722 prevalence; 209 of 537 melanomas
   (38.9 %) are predicted NV.
2. BKL recall 0.1008; 339 of 377 BKL cases missed.
3. The two classes that are *not* suppressed (AKIEC, VASC — the ones with the
   largest weights) have high recall and *terrible* precision (AKIEC:
   recall 0.7317, precision 0.1172, 226 false positives).
4. The model's own predicted-class distribution is distorted in exactly the
   direction a weak re-weighting predicts (§2.2).

**A counter-argument that must be stated:** the *ranking* is not the problem.
Macro OvR ROC-AUC is 0.8356 and MEL ROC-AUC is 0.7332, both clearly better
than chance. A model that had genuinely failed to learn the minority classes
would show near-chance AUC for them, not 0.73–0.94. The failure is in the
**decision rule**, not in the representation. This distinction is the single
most important conceptual result in this document and it drives
Recommendation R1.

---

## 3. B. Per-class performance

### 3.1 The per-class table (test split, recomputed independently)

| Class | Support | Precision | Recall | F1 | ROC-AUC | AP | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MEL | 537 | 0.5286 | 0.3445 | 0.4171 | 0.7332 | 0.4223 | 185 | 165 | 352 |
| NV | 1 664 | 0.7611 | 0.9038 | 0.8264 | 0.8922 | 0.9004 | 1 504 | 472 | 160 |
| BCC | 430 | 0.5615 | 0.5093 | 0.5341 | 0.8806 | 0.5853 | 219 | 171 | 211 |
| AKIEC | 41 | 0.1172 | 0.7317 | 0.2020 | 0.9384 | 0.1781 | 30 | 226 | 11 |
| BKL | 377 | 0.5000 | 0.1008 | 0.1678 | 0.7459 | 0.3092 | 38 | 38 | 339 |
| DF | 41 | 0.1333 | 0.0976 | 0.1127 | 0.7771 | 0.0814 | 4 | 26 | 37 |
| VASC | 28 | 0.2000 | 0.2857 | 0.2353 | 0.8820 | 0.2644 | 8 | 32 | 20 |

All 84 per-class fields were recomputed with an independent scikit-learn pass
over `predictions_test.json` and match the reported values to ≤ 1.1e-16.

### 3.2 Which classes cost the most Macro-F1?

Macro-F1 is the unweighted mean of the seven F1 values, so each class
contributes 1/7 = 14.3 % of the headline regardless of support. The deficit
against a perfect macro-F1 of 1.0:

| Class | F1 | Contribution to the 0.6435 macro-F1 deficit |
|---|---:|---:|
| **BKL** | 0.1678 | **11.9 %** |
| **DF** | 0.1127 | **12.7 %** |
| AKIEC | 0.2020 | 11.4 % |
| MEL | 0.4171 | 8.3 % |
| VASC | 0.2353 | 10.9 % |
| BCC | 0.5341 | 6.6 % |
| NV | 0.8264 | 2.5 % |

**BKL, DF, AKIEC and VASC together account for 46.9 % of the macro-F1
deficit** — more than the other three classes combined.

### 3.3 Most frequent misclassification pairs (test)

| Count | True → Predicted | Interpretation |
|---:|---|---|
| 209 | **MEL → NV** | Melanoma absorbed into nevus — the clinically most serious error |
| 165 | NV → MEL | The mirror image of the above |
| 143 | BKL → NV | BKL collapsed into the majority class |
| 79 | BCC → AKIEC | Over-predicted AKIEC absorbs BCC |
| 69 | BKL → AKIEC | " |
| 67 | BKL → MEL | BKL scattered into every other class |
| 64 | MEL → BCC | " |
| 63 | NV → MEL | " |

The confusion matrix is **not** dominated by one pair. It shows a model that
can distinguish nothing except NV, with BKL and MEL both leaking into NV and
AKIEC acting as a sink for everything.

### 3.4 MEL — special attention

MEL is the thesis's clinical focus and deserves separate treatment.

| Property | Value |
|---|---|
| Sensitivity (recall) | **0.3445** — 352 of 537 melanomas missed |
| Specificity | 0.9361 |
| Precision | 0.5286 |
| NPV | 0.8728 |
| ROC-AUC | 0.7332 |
| Average precision | 0.4223 (prevalence 0.1722 → **2.45× random**) |
| Predicted/true ratio | **0.65** |

**MEL is under-predicted, not merely under-recalled.** The model predicts MEL
on 350 images when 537 melanomas are present. A model with equal recall but
no under-prediction would emit ≈ 350 MEL predictions with a different
composition. The under-prediction is the *cause* of the low recall: the
argmax rule hands MEL to NV whenever NV scores higher.

The ROC-AUC of 0.7332 means the melanoma *ranking* is informative but
mediocre. Even a perfectly tuned operating point on this ranking cannot
reach clinical screening thresholds, because the underlying scores do not
separate melanoma from nevus well enough (§3.5 quantifies this).

### 3.5 The ranking/decision gap — quantified on the validation split

This is the central diagnostic result. For each class, the table compares the
F1 the model actually achieves at the argmax operating point with the **best
F1 reachable by sweeping that class's own threshold on the validation
split** (a decision-rule change, not a model change):

| Class | ROC-AUC | argmax F1 | Best F1 reachable by threshold | Gap | AUC/F1 |
|---|---:|---:|---:|---:|---:|
| MEL | 0.7679 | 0.4684 | 0.4638 | −0.005 | 1.64 |
| NV | 0.9189 | 0.8460 | 0.8497 | +0.004 | 1.09 |
| BCC | 0.8921 | 0.5121 | 0.5869 | **+0.075** | 1.74 |
| AKIEC | 0.9645 | 0.3121 | 0.4051 | **+0.093** | 3.09 |
| BKL | 0.7798 | 0.2682 | 0.3808 | **+0.113** | 2.91 |
| DF | 0.7483 | 0.2558 | 0.2680 | +0.012 | 2.93 |
| VASC | 0.9384 | 0.4250 | 0.5283 | **+0.103** | 2.21 |

**For 5 of 7 classes the model's ranking is materially better than its
decision.** BKL could reach F1 0.381 instead of 0.268 purely by moving its
operating point (+0.113); AKIEC +0.093; VASC +0.103; BCC +0.075. This is the
fingerprint of a **mis-set decision rule**, not of absent features.

**But the headroom is bounded.** A full 4-class prior-reweighting sweep on
validation (MEL ×{1…6} × BKL ×{1…4} × DF ×{1…3} × AKIEC ×{1, 0.75, 0.5},
420 combinations) found the best achievable macro-F1 is **0.4647**, against
the argmax baseline of **0.4411** — a gain of only **+0.0236**, and *balanced
accuracy actually falls* from 0.5184 to 0.5062 while accuracy falls from
0.6604 to 0.6526.

**Conclusion: re-tuning the operating point on the existing scores buys at
most ~0.02 macro-F1 and costs accuracy. The decision rule is worth fixing,
but it is not the answer.** The representation itself must improve.

---

## 4. C. Training behaviour

### 4.1 The full history

| Epoch | Train loss | Train acc | Train macro-F1 | Val loss | Val acc | Val macro-F1 | Epoch time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.0755 | 0.5152 | 0.2398 | 0.9566 | 0.6142 | 0.2589 | 1 741 s |
| 4 | 0.7832 | 0.6190 | 0.3728 | 0.7671 | 0.6393 | 0.3984 | 1 729 s |
| 10 | 0.7055 | 0.6401 | 0.4357 | 0.7378 | 0.6552 | 0.4269 | 1 709 s |
| 15 | 0.6683 | 0.6474 | 0.4614 | 0.7323 | 0.6545 | 0.4364 | 1 712 s |
| 20 | 0.6192 | 0.6667 | 0.4936 | 0.7362 | 0.6532 | 0.4221 | 1 651 s |
| **24** | 0.6057 | 0.6703 | 0.5048 | **0.7177** | 0.6679 | 0.4396 | 1 668 s |
| **26** | 0.6068 | 0.6727 | 0.5129 | 0.7378 | 0.6594 | **0.4419** | 1 643 s |
| 30 | 0.5900 | 0.6769 | 0.5236 | 0.7462 | 0.6591 | 0.4419 | 1 635 s |
| 34 | 0.5681 | 0.6800 | 0.5301 | 0.7435 | 0.6682 | 0.4420 | 1 630 s |
| 35 | 0.5633 | 0.6794 | **0.5397** | 0.7636 | 0.6594 | 0.4399 | 1 628 s |
| 36 | 0.5595 | 0.6811 | 0.5285 | 0.8031 | 0.6425 | 0.4091 | 1 642 s |

### 4.2 Diagnosis

**Overfitting: mild, and NOT the primary problem.** The train/validation
macro-F1 gap is +0.071 at the selected checkpoint (0.5129 vs 0.4419). It
grows slowly: −0.019 at epoch 0, +0.042 at 14, +0.071 at 26, +0.119 at 36.
This is a textbook mild overfit, but the magnitude does not explain a
0.3565 test macro-F1.

**Underfitting: partly present, and more important than overfitting.** The
training macro-F1 never exceeds 0.5397, and the training loss was still
falling monotonically at epoch 36 (0.5595, its minimum). The cosine schedule
was set for `t_max=50` but early stopping fired at epoch 37, so **13
scheduled epochs (26 % of the budget) never ran** and the learning rate never
reached its floor. The model was stopped while still improving on the training
objective.

**Unstable optimisation: ruled out.** The loss curve is smooth and monotone
decreasing on train and near-monotone on validation. The per-step losses in
the log are finite throughout. The AMP `GradScaler` state shows a healthy
scale (≥ 1024), so no systematic step skipping occurred.

**Class-specific learning failure: confirmed, and localised.** The training
log records only aggregate metrics — there are **no per-class training
metrics recorded anywhere**, which is itself a diagnostic gap (see R6). The
per-class failure is inferred from the confusion matrix: BKL is not
under-weighted (w = 1.035) but is under-predicted 5×, and AKIEC is
over-predicted 6×. This asymmetry is consistent with a decision-threshold
problem rather than a capacity problem.

**Insufficient convergence: partly confirmed.** The selected checkpoint
(epoch 26) is 11 epochs before the training-macro-F1 peak (epoch 35) and 10
epochs before the raw validation maximum (epoch 34, 0.441965 — only 0.000101
above the selected value, which the `min_delta = 0.0005` rule correctly
rejects). The checkpoint-selection arithmetic was independently replayed and
**is correct** (see §7.3). The model was nonetheless cut off while still
learning.

**A cost note that matters for any retraining plan:** the mean epoch time is
**1 681 s (28 min)**. 37 epochs ≈ 17.3 h on the GTX 1070. A 50-epoch run
costs ≈ 23.4 h. Any plan proposing several full retrainings must be costed
against this, or it will not be executed.

### 4.3 Learning-rate schedule

`scheduler: cosine`, `t_max: 50`, `t_min: 1e-6`, head LR 1e-4, backbone LR
1e-5, `warmup_epochs: 0`. With `t_max = 50` and early stopping at 37, the
cosine curve never completes its decay — the LR at epoch 36 is still ≈ 40 %
of its peak. This is a plausible contributor to the under-convergence
finding: the model is stopped at a relatively high learning rate.

---

## 5. D. Architecture and branch diagnosis

### 5.1 The branch ablation (validation split, same checkpoint, same images)

This is the decisive experiment. The **same** `best.pth` was run four times
over the **validation** split with individual branches disabled. The images
were pre-cached so that the variants differ *only* in the forward pass.

| Variant | Accuracy | Balanced acc. | Macro-F1 | Macro AUC | MEL sens. |
|---|---:|---:|---:|---:|---:|
| **FULL** (segmentation + metadata) | 0.6627 | 0.5172 | **0.4458** | **0.8598** | **0.3993** |
| no segmentation | 0.6077 | 0.4295 | 0.3588 | 0.8289 | 0.1615 |
| no metadata | 0.5902 | 0.3858 | 0.3586 | 0.8277 | 0.1198 |
| backbone only | 0.5349 | 0.2566 | 0.2207 | 0.7690 | 0.0254 |

Per-class F1:

| Class | FULL | no segmentation | no metadata | backbone only |
|---|---:|---:|---:|---:|
| MEL | 0.4762 | 0.2557 | 0.2037 | 0.0488 |
| NV | 0.8457 | 0.7995 | 0.7449 | 0.6992 |
| BCC | 0.5213 | 0.4598 | 0.3396 | 0.0706 |
| AKIEC | 0.3023 | 0.2846 | 0.3636 | 0.1739 |
| BKL | 0.2831 | 0.2222 | 0.2160 | 0.1217 |
| DF | 0.2444 | 0.1818 | 0.1613 | 0.0000 |
| VASC | 0.4474 | 0.3077 | 0.4810 | 0.4304 |

> The FULL row (0.6627 accuracy / 0.4458 macro-F1) is marginally above the
> separately-recorded validation evaluation (0.6604 / 0.4411) because this
> pass re-caches the images and re-runs the forward pass. The two agree to
> within 0.005, which is the expected AMP-vs-float32 inference difference and
> is the same effect the report documents in §10.

### 5.2 Interpretation

**Both branches are load-bearing. Neither is defective.**

- **Segmentation contributes +0.087 macro-F1 and +0.088 balanced accuracy.**
  Its effect is concentrated exactly where it should be: **MEL F1 +0.220,
  MEL sensitivity +0.238**. Removing the U-Net blend roughly *halves*
  melanoma sensitivity (0.3993 → 0.1615). This is the single most valuable
  component and it is working.
- **Metadata contributes +0.087 macro-F1 and +0.131 balanced accuracy**, with
  **MEL F1 +0.273 and MEL sensitivity +0.279**. The metadata branch is the
  largest single contributor to melanoma sensitivity.
- **The two branches are partly substitutable.** Each alone gives ≈ 0.359
  macro-F1; together they give 0.446. The interaction is positive but
  sub-additive (+0.225 for removing both vs +0.087 + 0.087).

**No branch is ineffective and none is mis-integrated.** Specifically checked
and confirmed correct:

| Component | Finding |
|---|---|
| EfficientNetV2-L | `tf_efficientnetv2_l.in1k`, `pretrained=True`, fingerprint `049d6eee229b4ab1`; 1 546 of 1 689 state-dict tensors; `partial` transfer mode (freeze all, unfreeze last 2 stages) — consistent with the report's "last 2 stages unfrozen" claim |
| U-Net integration | 104 segmenter tensors are **bit-identical** (max \|Δ\| = 0.0) to `runs/unet_20261111-234503/checkpoints/best.pth`; `freeze_segmentation=True`; the blend is `images*mask + per_image_mean*(1−mask)` with `per_image_mean = images.mean(dim=(2,3))` — the report's description is exact |
| Feature fusion | `concat` → projection to 256; `attention_apply_on='fused_vector'` (decision-A) — as reported |
| 1-D attention | Applied to the fused vector; `architecture_version=2`. The Grad-CAM rationale in §10 is correct: a 1-D vector has no spatial axis, so the backbone's last convolution is the only valid spatial target |
| Metadata encoder | `18 → 128 → 64 → 64`, BatchNorm, GELU, dropout 0.2 — as reported |
| Missing-metadata handling | The presence flag is computed from the **raw record** (`record_has_metadata`), never inferred from the encoded vector — correct, and the report's §13 description of the fix is accurate |
| Evaluation-time flag | `evaluation/evaluate.py:118` forwards the dataset's explicit `has_metadata` — the training/inference mismatch is genuinely fixed |

### 5.3 A real limitation of the segmentation branch (not a defect, a constraint)

The U-Net was trained on **ISIC 2018 only** — `segmentation_split_v1.csv`
contains 2 594 rows, all from `ISIC2018_Task*`, with `in_classification_manifest`
= `False` for 2 593 of them. The classifier manifest is **HAM10000 +
ISIC 2019**. So the segmenter is applied to an image population it never
saw.

**This is safe from a leakage standpoint and was verified to be so:** the
segmentation pool and the manifest share exactly **one** content-level
overlap (`ISIC_0012758`), and that row lands in the classifier's **train**
split, never in test. Zero segmentation images are classifier test rows.

But it is a **domain shift** that plausibly costs accuracy, and the report
does not currently mention it in §11 (it does note it in §11 item 10, but
frames it as a data-population point rather than a measurable branch
constraint). This should be stated as a limitation.

---

## 6. E & F. Data quality and metadata diagnosis

### 6.1 Preprocessing — no evidence of a defect

| Stage | Setting | Assessment |
|---|---|---|
| Hair removal | `dullrazor` | Standard; no defect indicated |
| Denoise | `fastNlMeansDenoising`, strength 5 | Enabled and preserved; no defect indicated |
| CLAHE | clip 2.0, grid 8 | Standard; no defect indicated |
| Resize | 224 × 224, bilinear | Standard for EfficientNetV2-L |
| Normalisation | ImageNet | Matches the pretrained backbone — **correct** |
| Augmentation | train-only: flip 0.5, rotation 30°, scale 0.15, translate 0.05 | Present and train-only |

**Nothing in the preprocessing is demonstrably harmful.** The project's own
memory probe (`reports/predefence_upgrade/segmentation_training_probe/denoise_lever.json`)
exists to attribute preprocessing cost, and the configuration was deliberately
preserved across the run. **No preprocessing change is recommended on
speculation**; §8 R4 proposes the controlled experiment instead.

**The one preprocessing observation worth recording:** `fastNlMeansDenoising`
is a non-local-means filter and is computationally expensive. The project's
own `denoise_lever.json` exists to measure exactly this. If it is consuming a
large share of the 28-minute epoch, it is also a candidate *cost* lever
(e.g. faster epochs → more epochs within the same wall-clock), which is a
different argument from "denoising hurts accuracy".

### 6.2 Duplicate / near-duplicate risk — measured, not assumed

The first Phase G pass recorded that near-duplicate exposure "could not be
quantified". **That was wrong**, and the corrected measurement is in the
companion audit (C-3, raised MEDIUM → HIGH). Summary:

| phash distance | Test rows with a near-duplicate in train/validation |
|---:|---:|
| 0 | **0** (0.00 %) |
| 2 | 22 (0.71 %) |
| 4 | 89 (2.85 %) |
| 6 | 305 (9.78 %) |
| ≤ 6 | **314 (10.07 %)** |

At the only tier where a pair is plausibly the same photograph (distance 0),
**no test row is affected**. The 10 % at distance ≤ 6 are ordinary clinical
near-neighbours, dominated by NV↔NV pairs. **No duplicate-driven inflation of
the test score is demonstrated.**

### 6.3 Source-dataset distribution differences — a real domain effect

| | HAM10000 | ISIC 2019 |
|---|---:|---:|
| Test samples | 1 507 | 1 611 |
| Accuracy | 0.7167 | 0.5636 |
| Balanced accuracy | 0.3749 | 0.3744 |
| Macro-F1 | 0.3393 | 0.3049 |
| MEL sensitivity | **0.1709** | **0.4169** |
| MEL specificity | 0.9785 | 0.8896 |

The 15.3-point accuracy spread is almost entirely a **class-prior effect**:
HAM10000's test split is 69 % NV, so accuracy is high while balanced accuracy
is essentially identical to ISIC 2019's (0.3749 vs 0.3744). The meaningful
difference is **melanoma sensitivity: 0.1709 vs 0.4169**, a factor of **2.44×**
(the report says "almost three-fold" — see C-22 in the companion audit).

### 6.4 Metadata — available, correct, and strongly confounded

**Availability and provenance (all verified, nothing fabricated):**

| Field | Status | Coverage |
|---|---|---|
| `age` | Available | 21 096 / 21 219 rows carry an age |
| `sex` | Available | 21 096 / 21 219 |
| `location_normalized` | Available | 19 670 / 21 219 usable |
| `lesion_duration` | **Structurally unavailable** | Not imputed — correctly refused |
| `family_history` | **Structurally unavailable** | Not imputed — correctly refused |
| `skin_type` | **Structurally unavailable** | Not imputed; PAD-UFES-20 excluded by design rule 7 |

The refusal to fabricate Fitzpatrick/skin-type from the image is correct and
must be preserved.

**The confound (this is the important finding).** Joining the manifest to the
raw HAM10000 and ISIC 2019 metadata and cross-tabulating against the class
label:

*Location ↔ class:*

| Class | head/neck share | anterior torso |
|---|---:|---:|
| AKIEC | **42.8 %** | 5.2 % |
| BKL | **40.5 %** | 18.3 % |
| BCC | **34.1 %** | 33.5 % |
| MEL | 20.2 % | 31.8 % |
| NV | **6.1 %** | 31.2 % |

*Age ↔ class (mean age):* NV 45.3 · DF 51.7 · VASC 53.2 · MEL 60.5 ·
BKL 63.4 · BCC 65.7 · **AKIEC 66.5**. NV is 20 years younger than BCC/AKIEC
on average.

*Dataset ↔ class:* **AKIEC is 100 % HAM10000**; BCC is 84.5 % ISIC 2019;
NV is 61.5 % HAM10000.

**A metadata-only predictor** (dataset + location + age-decile + sex, fitted
in-sample on all 21 219 rows) reaches **0.6107 accuracy** — against the
hybrid model's 0.6376 accuracy and a 0.5089 majority-class baseline. Its
per-class recall is NV 0.904, BCC 0.525, MEL 0.231, BKL 0.195, VASC 0.028,
AKIEC 0.031, DF 0.000.

**Interpretation.** The metadata branch is genuinely informative, which is
exactly why the ablation shows it contributing +0.087 macro-F1. **But a large
part of that information is a non-causal site/dataset/age proxy for the
label**, because the two source corpora differ in both imaging protocol and
case mix. Consequences:

1. The metadata branch's measured contribution **cannot be read as clinical
   reasoning**. It must be described as a *dataset-and-site proxy*, not as
   evidence that the model reasons over patient factors.
2. The metadata branch is the main reason the model can reach 53 % MEL
   sensitivity in the full configuration while the backbone alone manages
   2.5 %. On a population with a different site/dataset mix, that advantage
   may not transfer. **This is a generalisation risk that must be disclosed
   in §11 and in the thesis's limitations.**
3. It does not explain the *low* performance — the proxy is only 0.61
   accurate on its own. But it caps how much of the reported performance is
   attributable to image evidence.

**Metadata is being passed correctly.** The explicit `has_metadata` flag is
computed from the raw record and forwarded at both training and evaluation
time, so there is no train/inference mismatch. The metadata encoder was
fitted on the **train split only** (15 024 rows), so no validation/test
information leaked into the encoder's normalisation statistics.

---

## 7. Additional verifications

### 7.1 Everything the report claims about integrity is true

| Claim | Verification |
|---|---|
| 13/13 integrity checks passed | Re-hashed all 20 baseline checkpoints independently: **20/20 byte-identical, 0 changed, 0 missing, 0 added, 0 removed** |
| Manifest / splits unchanged | SHA-256 matches `integrity_baseline.json` for all three protected files |
| Segmenter reproduces the trained U-Net exactly | 104/104 tensors, max \|Δ\| = **0.0** |
| No weights modified | All 20 checkpoints re-hashed unchanged after every audit step |

### 7.2 Every headline metric is reproducible

All 14 global metrics, all 84 per-class fields, both per-dataset blocks and
the full confusion matrix were recomputed with an independent scikit-learn
pass over `predictions_test.json`. **Maximum absolute deviation: 1.1e-16**
(FP rounding). The report's numbers are correct.

### 7.3 The checkpoint-selection arithmetic is correct

Replaying the trainer's rule (`monitor=val_macro_f1`, `min_delta=0.0005`,
`patience=10`, mode=max) over `training_history.csv` reproduces
**epoch 26 / 0.44186397514332537** exactly — matching the stored checkpoint
payload. The raw history maximum (0.441965 at epoch 34) exceeds the selected
value by **0.000101**, which is below the `min_delta` threshold, so epoch 34
correctly did not replace the checkpoint. `best.pth` was written at epochs
0, 1, 2, 4, 5, 15, 24, 26. Early stopping fired at epoch 36 with the counter
at 10. **The report's §2 explanation is exactly right.**

### 7.4 The test split was never used for tuning

- The trainer binds `train_loader, val_loader, _` and discards the test
  loader; the log ends *"Test evaluation must be performed separately after
  model selection."*
- The Grad-CAM examples are **100 % validation** samples (42/42 join to a
  manifest row with `split == "validation"`).
- The `internal_holdout_v1.csv` file was not withheld from training (the
  classifier trained on all 15 024 train rows). That file belongs to an
  earlier phase and is not the classifier's holdout — **not a defect in this
  run**, but it means the name "internal holdout" is misleading and should
  not be described as a held-out set in the thesis.

---

## 8. G. Ranked improvement recommendations

Each recommendation states the suspected issue, the evidence, the expected
benefit, the risk, the required experiment, and whether it needs retraining
and whether it can be validated on the validation split alone.

### R1 — Replace or recalibrate the class-weighting scheme  ★★★★★

| Field | Content |
|---|---|
| **Suspected issue** | The effective-number weighting (β = 0.999) is far weaker than the imbalance it targets: it yields a 7.1× max/min ratio where the inverse-frequency ratio is 99×, and it *down-weights* MEL (0.857) relative to NV (0.809) only marginally while NV is 2.66× more frequent |
| **Evidence** | §2.2 — reproduced weights match the log to 0.0005; the trained model predicts MEL at 0.65× its true prevalence and BKL at 0.20× |
| **Expected benefit** | Direct attack on the two largest macro-F1 contributors. A weight ratio of ~10–20× on MEL and BKL should raise both recalls. **Bounded by §3.5: re-weighting the *existing* scores buys ≤ +0.024 macro-F1, so the gain must come from retraining, not post-hoc re-weighting** |
| **Risk** | Over-correction inflates false positives and destroys the 0.9361 MEL specificity; AKIEC is already over-predicted 6.24×, so a uniform increase would make it worse. **Do not simply raise all weights** — rebalance *relative to* the current values |
| **Required experiment** | Sweep `class_weighting.strategy` ∈ {effective_number (β ∈ {0.99, 0.999, 0.9999}), inverse_frequency, none} × `cap` ∈ {10, 30} with the focal loss fixed at γ = 2.0. 6–8 training runs |
| **Retraining?** | **Yes** — the loss changes the gradient the network sees |
| **Validation-only?** | **Yes** — select on `val_macro_f1`; the test split is untouched |

### R2 — Add a class-balanced sampler  ★★★★★

| Field | Content |
|---|---|
| **Suspected issue** | Plain `shuffle=True`; every epoch is 51 % NV. DF is seen 151 times/epoch and VASC 195 times/epoch against NV 7 650 |
| **Evidence** | `data/pipeline.py:1023` — no `WeightedRandomSampler` in the codebase; §2.3 |
| **Expected benefit** | More effective gradient steps per minority class. Pairs naturally with R1: the sampler changes *which* samples are seen, the weight changes *how much each counts* |
| **Risk** | Sampling with replacement reduces the effective number of distinct minority images per epoch (151 for DF), which can increase overfitting on DF. Combined with a strong class weight it can destabilise training |
| **Required experiment** | `WeightedRandomSampler` with `num_samples = len(train)` and the per-class counts, evaluated alone and in combination with R1. 2–4 training runs |
| **Retraining?** | **Yes** |
| **Validation-only?** | **Yes** |

### R3 — Extend training to the full cosine schedule and re-tune the monitor  ★★★★☆

| Field | Content |
|---|---|
| **Suspected issue** | Early stopping at epoch 37 of a 50-epoch cosine schedule (t_max = 50) means 26 % of the budget never ran and the LR never decayed. Training macro-F1 was still rising at the cut-off (peak 0.5397 at epoch 35); training loss was still falling monotonically at epoch 36 |
| **Evidence** | §4.1–4.3 — full history; `early_stopping.patience = 10`; `scheduler_config.t_max = 50` |
| **Expected benefit** | LR decay typically produces a further macro-F1 gain of 0.02–0.05 and, more importantly, would let the model leave the region where the val macro-F1 oscillates within ±0.005 (epochs 26–34 are all within 0.0002 of each other) |
| **Risk** | 13 extra epochs ≈ **6 h** of GPU time. The val loss minimum was at epoch 24, so more epochs may also over-fit — which is why this must be paired with the monitor change below |
| **Required experiment** | (a) Extend `t_max` to the true run length and raise `patience` to 20; (b) separately, switch the early-stopping monitor from `val_macro_f1` to `val_loss` (which is smoother and its minimum sits at epoch 24, closest to the selected checkpoint). Run separately, not together, so the effects are attributable |
| **Retraining?** | **Yes** |
| **Validation-only?** | **Yes** |

### R4 — Controlled preprocessing ablation on the validation split  ★★★☆☆

| Field | Content |
|---|---|
| **Suspected issue** | `dullrazor` hair removal + `fastNlMeansDenoising` strength 5 + CLAHE are all enabled; each may be removing signal (hair removal can erase follicular structures that distinguish BKL from MEL; denoising can soften pigment borders). **No evidence either way exists yet** |
| **Evidence** | The configuration is preserved from the YAML; no ablation has been run. The project's own `denoise_lever.json` measures *cost*, not *accuracy* |
| **Expected benefit** | Unknown — that is the point of the experiment. It is a plausible route to a BKL/MEL gain, which is where the deficit is concentrated |
| **Risk** | **Removing denoising or hair removal may increase noise sensitivity and hurt robustness**; it also changes the input distribution the pretrained backbone expects, so it may need a retrain to be judged fairly. Conversely, hair removal is a well-established dermoscopy step, and removing it is *not* obviously an improvement |
| **Required experiment** | Train-only ablations, one stage at a time: (i) baseline, (ii) no denoise, (iii) no hair removal, (iv) no CLAHE. **Each must be a full retrain** — the evaluation-time ablation would be unfair because the network was trained on the processed distribution |
| **Retraining?** | **Yes** |
| **Validation-only?** | **Yes** |

### R5 — Calibrate and report the decision rule explicitly  ★★★☆☆

| Field | Content |
|---|---|
| **Suspected issue** | The model is evaluated at a single argmax operating point that is poorly matched to a balanced objective: 5 of 7 classes would reach a materially higher F1 at a swept threshold |
| **Evidence** | §3.5 — on validation, the per-class F1 gap reaches +0.113 (BKL); but a joint re-weighting sweep yields only +0.024 macro-F1 |
| **Expected benefit** | +0.02 macro-F1 at best, with **balanced accuracy falling** — so this is primarily a *reporting and clinical-communication* improvement, not a performance fix. It also lets the thesis state the achievable sensitivity/specificity trade-off honestly |
| **Risk** | If the thresholds are selected on validation and then reported on test, the test result becomes a *selected* quantity and the "single evaluation" property is lost. **The thresholds must be frozen before any test evaluation, and the selection procedure must be documented** |
| **Required experiment** | Select per-class thresholds on validation by maximising macro-F1; freeze them; apply to the test set exactly once, if at all |
| **Retraining?** | **No** |
| **Validation-only?** | **Yes** — and the thresholds must be frozen before the test pass |

### R6 — Record per-class training metrics  ★★★☆☆

| Field | Content |
|---|---|
| **Suspected issue** | The trainer logs only aggregate metrics. Per-class training behaviour — the single most direct diagnostic for a class-specific failure — is invisible |
| **Evidence** | §4.2 — `train_hybrid.log` contains only `train_loss`, `train_acc`, `train_f1`, `val_loss`, `val_acc`, `val_f1`; zero occurrences of any per-class metric |
| **Expected benefit** | Converts the current *inference* about class-specific failure (from the confusion matrix) into a direct measurement. Would immediately confirm or refute the "decision-rule, not capacity" conclusion |
| **Risk** | **None** — a logging change only |
| **Required experiment** | Extend the trainer's metric logging to per-class precision/recall/F1 and per-class prediction counts. Apply to any R1/R2 run |
| **Retraining?** | **No** (but the change only becomes visible in a subsequent run) |
| **Validation-only?** | **Yes** |

### R7 — Domain-shift the segmenter to the classification population  ★★☆☆☆

| Field | Content |
|---|---|
| **Suspected issue** | The U-Net was trained exclusively on ISIC 2018 and is applied to HAM10000 + ISIC 2019 — an unmeasured domain shift. It is nevertheless the most valuable branch (MEL sensitivity +0.238 without it) |
| **Evidence** | §5.3 — `segmentation_split_v1.csv` is 100 % ISIC 2018, `in_classification_manifest = False` for 2 593/2 594 rows |
| **Expected benefit** | A better-matched mask could raise the branch's already-large contribution. **Speculative — the ablation shows the branch works well even with the shift** |
| **Risk** | **High effort.** The segmentation split has only 2 594 rows, 2 205 of them train. Re-deriving it would touch the segmentation split, which the strict rules forbid in this phase. HAM10000/ISIC 2019 have no segmentation masks in this project, so genuinely improving this may not be possible with the available data |
| **Required experiment** | If segmentation masks for HAM10000/ISIC 2019 are obtained, retrain the U-Net on a mixed ISIC 2018 + HAM10000 population and re-run the validation ablation. **Out of scope until masks exist** |
| **Retraining?** | **Yes** (both the U-Net and the classifier) |
| **Validation-only?** | **Yes** |

### R8 — Disclose the metadata confound  ★★★☆☆

| Field | Content |
|---|---|
| **Suspected issue** | The metadata branch carries a strong non-causal site/dataset/age proxy for the label. A metadata-only predictor reaches 0.6107 accuracy |
| **Evidence** | §6.4 — location↔class and age↔class cross-tabs; AKIEC is 42.8 % head/neck vs NV 6.1 %; AKIEC is 100 % HAM10000 |
| **Expected benefit** | **No performance benefit — this is a disclosure and framing requirement.** It materially changes how the +0.087 metadata contribution must be described in the thesis: as a dataset/site proxy, not clinical reasoning |
| **Risk** | Low. Weakens the apparent novelty of the multimodal contribution, but a disclosed confound is far better than an undiscovered one discovered by an examiner |
| **Required experiment** | None required — the analysis is complete. Optionally: a site-stratified evaluation (per-location subgroup macro-F1) to quantify how much of the metadata gain survives within a single site |
| **Retraining?** | **No** |
| **Validation-only?** | **Yes** — the subgroup analysis can be run on validation |

---

## 9. Proposed next experiments

Ordered by information value per GPU-hour. **Each is selected on
`val_macro_f1`; the test split is not touched by any of them.**

| # | Experiment | Runs | GPU cost | Tests |
|---|---|---:|---:|---|
| E1 | Extend the cosine schedule (`t_max` = actual run length, `patience` = 20) | 1 | ~23 h | R3 |
| E2 | `class_weighting.strategy = inverse_frequency`, `cap` = 30 | 1 | ~23 h | R1 |
| E3 | `WeightedRandomSampler` on the train split | 1 | ~23 h | R2 |
| E4 | E2 + E3 combined | 1 | ~23 h | R1 × R2 interaction |
| E5 | Switch the early-stopping monitor to `val_loss` | 1 | ~23 h | R3 (b) |
| E6 | No-denoise ablation (full retrain) | 1 | ~23 h | R4 |
| E7 | No-hair-removal ablation (full retrain) | 1 | ~23 h | R4 |
| E8 | 3 seeds of the best configuration | 3 | ~69 h | Run-to-run variance — **currently unknown and needed for any CI** |
| E9 | Per-class metric logging enabled | folded into E1–E8 | — | R6 |

**Cost reality check:** one 50-epoch run is ≈ 23 h on the GTX 1070 (mean epoch
time 1 681 s). E1–E7 is ≈ 7 × 23 h ≈ **160 h (≈ 7 days)**. E1–E8 is ≈ 230 h
(≈ 10 days). This is the binding constraint on any plan and must be stated
plainly rather than assumed away.

**Sequencing advice.** Run **E1** first: it is a single run with the
strongest independent prior (the schedule demonstrably did not complete), it
needs no code changes, and its result determines how many of the other
experiments are worth their GPU cost. Run **E2 and E3 in parallel** only if
two GPUs are available; otherwise E4 (combined) is a better use of time than
E3 alone, because R1 and R3 address the same failure mode and the interaction
is what matters.

---

## 10. Expected risks and limitations of this diagnosis

1. **The operating-point headroom is small.** §3.5 bounds the gain from any
   decision-rule change at ≈ +0.024 macro-F1 on validation. No combination of
   threshold changes will move this model into clinical usefulness.
2. **No multi-seed estimate exists.** Every number in this document is from
   one run. The ±0.005 noise in the validation macro-F1 between epochs 26 and
   34 suggests run-to-run variance of at least that order. **Any claim that a
   configuration "improved" macro-F1 by less than ~0.02 on a single seed is
   not supported by the available evidence.**
3. **The branch ablation is a forward-pass ablation, not a retrain.** It
   measures what each branch contributes *to this trained model*. It does not
   prove that a model trained without a branch would be equally good — the
   ablation's "no segmentation" and "no metadata" variants are off-distribution
   for the network. Treat the magnitudes as upper bounds on the branch's
   contribution.
4. **The metadata confound analysis is in-sample.** The 0.6107 accuracy for
   the metadata-only predictor is an in-sample fit; an out-of-sample estimate
   would be lower. The *direction* and the *per-class pattern* are the
   findings, not the exact number.
5. **Preprocessing recommendations are untested hypotheses.** §6.1 states
   what is *known* (the configuration) and explicitly declines to recommend a
   change on speculation. R4 exists to test it properly.
6. **The near-duplicate exposure at distance ≤ 6 (10.07 % of test rows) is
   not zero.** The evidence says these are clinical near-neighbours rather
   than duplicates, but the thesis must disclose the measurement.
7. **Nothing here has been validated on the test split.** Every causal
   claim in this document rests on training and validation evidence. The test
   numbers appear only as cross-checks of the report's own accuracy.
8. **The architecture was not changed and should not be changed on this
   evidence.** The ablation shows every component is contributing. The
   problem is the *optimisation*, not the *design*.

---

## 11. Retraining recommendation

**Retraining is recommended — conditionally, and not immediately.**

| Condition | Recommendation |
|---|---|
| The thesis deadline permits ~7 days of GPU time | **Proceed with E1–E8.** The evidence is strong enough to justify it. |
| The deadline permits < 3 days | **Run E1 only** (extend the cosine schedule). It is the single highest-value change per GPU-hour and requires no code changes. |
| The deadline permits < 1 day | **Do not retrain.** Fix the reporting defects in the companion audit, disclose the limitations, and present the model as an honest negative/partial result with a validated protocol. **A protocol that survives scrutiny is worth more than a better number obtained illegitimately.** |

**What must not be done:** do not change the model architecture, do not
re-create the split, do not re-run the final test evaluation to try different
weights, and do not select any configuration on test metrics. The single
evaluation of the test split that has already been performed is the
headline result and should remain the headline result, with any retrained
model reported as a **separate, clearly-labelled follow-up experiment** on a
fresh test evaluation only after all selection is complete and frozen.

---

## 12. Artefact index

| Artefact | Path |
|---|---|
| This document | `reports/final_evaluation/hybrid_20261114-103420/phase_h_performance_diagnosis.md` |
| Companion academic audit | `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md` |
| Final evaluation report (audited) | `reports/final_evaluation/hybrid_20261114-103420/final_evaluation_report.md` |
| Saved test predictions | `reports/final_evaluation/hybrid_20261114-103420/predictions_test.json` |
| Saved validation predictions | `reports/final_evaluation/_valcheck_hybrid_20261114-103420/predictions_val.json` |
| Evaluation metrics (JSON) | `reports/final_evaluation/hybrid_20261114-103420/evaluation_test.json` |
| Training history | `runs/hybrid_20261114-103420/training_history.csv` |
| Training log | `runs/hybrid_20261114-103420/train_hybrid.log` |
| Run configuration | `runs/hybrid_20261114-103420/config.yaml` |
| Data summary | `runs/hybrid_20261114-103420/data_summary.json` |
| Audited manifest | `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` |
| Perceptual-hash candidates | `reports/dataset_inspection/perceptual_hash_candidates.csv` |
| U-Net validation evaluation | `reports/predefence_upgrade/unet_validation_evaluation/summary.json` |
| Metadata availability audit | `reports/predefence_upgrade/metadata_availability_audit.md` |
| Integrity verification | `reports/final_evaluation/hybrid_20261114-103420/integrity_verification.json` |
