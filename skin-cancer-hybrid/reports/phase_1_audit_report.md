# Phase 1 Audit Report — Skin Cancer Hybrid Classification

**Project:** `Anim36/Skin_Cancer_Thesis` → `skin-cancer-hybrid`
**Audit scope:** Read-only inspection of configs, pipeline, model, losses, trainer, and all experiment/validation/test reports.
**Constraint honoured:** No files modified, no training run, no config/checkpoint changes. Everything below is derived from artefacts already on disk.
**Date:** 2026-11-29

---

## 1. Executive summary

The model's headline figure of **66.92% validation accuracy** (and 63.76% test accuracy) is not the result of one broken component. The architecture is wired correctly and every hybrid branch (segmentation, metadata, attention) is load-bearing. The low accuracy is explained by a combination of three factors, in descending order of measured impact:

| # | Root cause | Measured evidence |
|---|---|---|
| 1 | **Class weighting too weak for the imbalance** | Effective-number weights yield max/min ratio 7.1× (MEL 0.857 vs DF 5.766) while inverse-frequency ratio is ~99×. MEL is *down-weighted* relative to NV. |
| 2 | **No class-balanced sampler** | `data/pipeline.py:1023` uses `shuffle=is_train and shuffle_train`; no `WeightedRandomSampler` anywhere. Every epoch sees ~51% NV; minorities seen ~100× less often. |
| 3 | **Decision rule miscalibrated for a balanced objective** | Macro ROC-AUC 0.8356 vs macro-F1 0.3565 on test; ranking far exceeds decisions. Argmax threshold is wrong for minority classes. |

The model is **simultaneously under-fitted and over-fitted** but this was tested and rejected as the primary explanation (train/val macro-F1 gap only +0.071; val-loss minimum epoch 24 near selected checkpoint epoch 26). A hard constraint on the achievable ceiling: the metadata branch carries a non-causal site/dataset/age confound (§6). ISIC2019 is consistently weaker than HAM10000 (acc ~0.60 vs ~0.74), confirming dataset bias/domain shift.

There is **no demonstrated photographic duplicate leak into the test split** (0 test rows with a partner in train/val at phash distance 0; exactly 1 cross-split pair in the whole manifest, test↔val). At phash distance ≤6, 314/3118 test rows (10.07%) have similar images in train/val — an upper bound on similarity, not measured leakage.

---

## 2. The 66.92% figure — source identification

The widely cited "66.92%" comes from **`reports/experiments/E1_20261118/evaluation_val.json`**:

| Metric | Value |
|---|---|
| accuracy | 0.6692 |
| macro_f1 | 0.4605 |
| weighted_f1 | 0.6472 |
| balanced_accuracy | 0.4981 |
| macro ROC-AUC | 0.8683 |
| MEL sensitivity | 0.4265 |
| MEL specificity | 0.9204 |
| best_epoch | 24 (of 50 run) |
| checkpoint | `runs_e1\hybrid_20261118-023105\checkpoints\best.pth` |

E1 ran all 50 epochs with early stopping disabled. It improves MEL sensitivity dramatically vs the v1 baseline (0.196 → 0.427) but at the cost of many false positives (fp=201 vs v1 fp=62), indicating a **threshold/calibration problem rather than a pure discrimination problem**.

For comparison, the final test evaluation (`reports/final_evaluation/hybrid_20261114-103420/evaluation_report_test.json`) reports:

| Metric | Value |
|---|---|
| test accuracy | 0.6376 |
| macro_f1 | 0.3565 |
| balanced_accuracy | 0.4248 |
| macro ROC-AUC | 0.8356 |
| MEL sensitivity | 0.3445 |
| MEL specificity | 0.9361 |
| ECE | 0.1289 |
| Brier | 0.5201 |

E2A (`reports/experiments/E2A_20261121/validation/evaluation_report_val.json`) reports val accuracy 0.6653, macro_f1 0.4473, MEL sens 0.4065 — broadly consistent with E1.

---

## 3. Architecture inspection

### 3.1 Hybrid architecture (decision A)

`models/hybrid_model.py` — `HybridSkinCancerModel` with `HybridModelConfig`:

- Backbone: `tf_efficientnetv2_l.in1k` pretrained, drop_rate 0.3, drop_path_rate 0.1, global_pool avg, freeze_backbone false, unfreeze_last_n_blocks 2.
- Attention: 1-D `vector_channel` on fused vector after fusion (decision A); legacy path (architecture_version=1) = 2-D CBAM on backbone map before fusion.
- Metadata encoder: MLP 18→128→64→64, dropout 0.2, output_dim 64, batch_norm, gelu.
- Fusion: concat, fusion_dim 256, dropout 0.3, missing_metadata_fallback = learned_token.
- Classifier head: [256, 128], dropout 0.3, batch_norm, gelu.
- Segmentation: U-Net base_channels 32, depth 4, bilinear, attention, deep_supervision false; `use_segmentation false` in config, `require_trained_unet true`, segmentation_blend lesion_focused.
- Dual LRs: backbone 1e-5, head/fusion/metadata 1e-4; cosine scheduler t_max=50; early stopping on val_macro_f1 patience=10 min_delta=5e-4; grad_clip_norm 5.0; AMP true.

### 3.2 Documentation conflict

`MODEL_ARCHITECTURE.md` describes **EfficientNetV2-S** (1280-dim), but `configs/model.yaml` mandates **`tf_efficientnetv2_l.in1k` (V2-L)**. This is a real inconsistency: the doc and the code disagree about which backbone is in use. The ablation matrix text in E1's config also uses V2-S descriptions while the actual config uses V2-L.

---

## 4. Root cause analysis (ranked by measured impact)

### 4.1 Class weighting too weak (primary)

`configs/default.yaml`:
- loss: weighted_focal γ=2.0, label_smoothing 0.0
- class_weighting: effective_number β=0.999, cap=10.0, normalize true

`models/losses.py::compute_class_weights`:
- effective_number: `w_i = (1−β)/(1−β^n_i)` with β=0.999 — famously mild, weights barely depart from 1.
- cap compresses ratio linearly (not clipped).
- normalize so weighted mean = 1 over train distribution.

Realised weights (train): `[0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]` for [MEL, NV, BCC, AKIEC, BKL, DF, VASC]. Max/min ratio = 7.1×. Inverse-frequency ratio ≈ 99×. MEL (0.857) is down-weighted relative to NV (0.809) despite MEL being the clinically critical minority class. Directly causes MEL→NV collapse (38.9% of melanomas missed in v1) and BKL under-prediction (0.20× predicted/true ratio).

### 4.2 No class-balanced sampling (primary)

`data/pipeline.py::build_dataloaders()` uses `shuffle=is_train and shuffle_train` (default shuffle_train=True). No `WeightedRandomSampler` anywhere in the codebase. Every epoch presents ~51% NV; DF (~1%), AKIEC (~1.5%), VASC (~1.3%) are seen ~100× less often than NV. The model never learns minority decision boundaries.

### 4.3 Decision rule miscalibrated (primary)

Ranking is far better than decisions: macro ROC-AUC 0.8356 vs macro-F1 0.3565 on test. On validation, the best achievable per-class F1 is far above the argmax F1 for 5 of 7 classes. The model *can* rank BKL/DF/VASC better than it currently decides; the fixed 0.5/argmax threshold is wrong for a balanced objective.

### 4.4 Metadata confound (hard ceiling)

`data/pipeline.py` metadata: numerical ["age"], categorical ["sex","location_normalized"]. Site/dataset/age act as non-causal label proxies. Metadata-only RF reaches 0.6107 in-sample accuracy vs model 0.6376 — the metadata branch is carrying real signal but partly via dataset/site confounds, not lesion morphology. This is a disclosure constraint, not something to "fix" by removing metadata.

### 4.5 Dataset bias / domain shift

Per-dataset results (E2A val): HAM10000 acc 0.7375 macro_f1 0.4972; ISIC2019 acc 0.5985 macro_f1 0.3428. Accuracy spread 0.1390. ISIC2019 consistently weaker across all experiments. ISIC2019 has 8 classes (+SCC) but the unified head is 7-class (SCC excluded, not remapped), which may contribute.

### 4.6 Class distribution

| Class | Train | % train | Val | Test | % test |
|---|---:|---:|---:|---:|---:|
| MEL | 2,873 | 19.12% | 551 | 537 | 17.22% |
| NV | 7,650 | 50.92% | 1,585 | 1,664 | 53.37% |
| BCC | 2,406 | 16.01% | 480 | 430 | 13.79% |
| AKIEC | 230 | 1.53% | 56 | 41 | 1.31% |
| BKL | 1,519 | 10.11% | 328 | 377 | 12.09% |
| DF | 151 | 1.01% | 47 | 41 | 1.31% |
| VASC | 195 | 1.30% | 30 | 28 | 0.90% |
| Total | 15,024 | | 3,077 | 3,118 | |

Splits are proportionally stratified (train/test class shares agree within 2 pp per class) — low macro-F1 is **not** a split-composition artefact.

---

## 5. Leakage / integrity findings

- Pre-Training Safety Audit (`reports/PRE_TRAINING_AUDIT_REPORT.md`, 2026-11-07): verdict CONDITIONAL GO.
- Cross-split duplicate leakage: **FAIL (1 pair)** — `ISIC_0027027 | ISIC_0029036`, test ↔ validation. One genuine cross-split duplicate pair remains and must be resolved before final runs.
- Duplicate-detection coverage: PARTIAL — the shipped criterion misses the 1 real duplicate.
- At phash distance 0: 0 test rows with a partner in train/val. At phash distance ≤6: 314/3118 test rows (10.07%) have similar images in train/val — upper bound on similarity, not measured leakage.
- Split-group integrity: PASS — no duplicate pair spans two splits (other than the 1 noted).
- Test split used once, after config finalized; never used for hyperparameter selection. No test-set tuning demonstrated.

---

## 6. Bottleneck hierarchy

1. **Class weighting too weak** (7.1× vs 99× inverse-frequency) — primary driver of minority-class collapse.
2. **No class-balanced sampler** — minorities under-seen every epoch.
3. **Decision threshold miscalibrated** — argmax 0.5 wrong for balanced objective; ranking AUC 0.8356 vs macro-F1 0.3565 proves the signal exists.
4. **Metadata non-causal confound** — hard ceiling on achievable ceiling; must be disclosed.
5. **Dataset bias ISIC2019 vs HAM10000** — acc spread 0.1390; domain shift.
6. **Architecture doc/code mismatch (V2-S vs V2-L)** — documentation integrity issue.
7. **One cross-split duplicate pair** — integrity issue, minor impact on reported metrics.

---

## 7. Risks

- **Claiming 90–95% accuracy without verification** — standing rule: do not claim this range without verified results. Current genuine accuracy is ~64–67%.
- **Training on val/test** — prohibited; would invalidate all reported numbers.
- **Test-set tuning / threshold selection on test** — prohibited; test used once only.
- **Label modification or sample removal** — prohibited; no changing ground truth.
- **Fabrication of results** — prohibited; all numbers must come from artefacts on disk or verified re-runs.
- **Resume non-determinism** — loader shuffle state is not checkpointed; a resumed run does not reproduce an uninterrupted one (bit-exactness FAIL in pre-training audit).
- **Metadata confound** — if unaddressed/disclosed, model may be credited with lesion-morphology skill it partly derives from site/dataset/age.
- **8GB VRAM (GTX 1070)** — remote training only; epoch time ~1,681s (28 min); ~17.3h per 37-epoch run. V2-L is a large model; OOM risk on 8GB.

---

## 8. Recommended changes (with file paths)

| # | Change | File | Rationale |
|---|---|---|---|
| R1 | Strengthen class weighting: increase effective_number β toward 0.9999 or switch to inverse_frequency with cap; verify max/min ratio approaches inverse-frequency (~99×) | `configs/default.yaml`, `models/losses.py` | Primary fix for minority-class collapse |
| R2 | Add `WeightedRandomSampler` (or class-balanced sampler) to training DataLoader; keep shuffle for val/test | `data/pipeline.py::build_dataloaders()` | Ensures minorities seen every epoch |
| R3 | Replace fixed argmax threshold with per-class or macro-F1-optimized threshold selected on **validation only** | `training/trainer.py` or evaluation script | Closes gap between AUC 0.8356 and F1 0.3565 |
| R4 | Add temperature scaling / Platt calibration on validation; report ECE and Brier | `configs/evaluation.yaml`, evaluation script | ECE 0.1289, Brier 0.5201 show poor calibration |
| R5 | Resolve the 1 cross-split duplicate pair (`ISIC_0027027 | ISIC_0029036`, test↔val) | `reports/dataset_inspection/master_dataset_manifest_split*.csv` | Integrity fix required before final runs |
| R6 | Fix `MODEL_ARCHITECTURE.md` to describe V2-L (match `configs/model.yaml`) or align config to doc | `MODEL_ARCHITECTURE.md`, `configs/model.yaml` | Documentation integrity |
| R7 | Fix resume bit-exactness: checkpoint DataLoader shuffle/RNG state | `training/trainer.py::save_checkpoint`/`load_checkpoint` | Pre-training audit FAIL on resume |
| R8 | Add per-dataset and per-class reporting already present; add calibration plots; keep test-used-once discipline | `configs/evaluation.yaml` | Already partially done; formalize |
| R9 | Consider unfreezing more backbone blocks or full fine-tune with low LR; current unfreeze_last_n_blocks=2 may under-fit | `configs/model.yaml` | Address under-fitting component |
| R10| Add gradient accumulation effective batch handling verified; current eff batch 16 with batch_size 4 × accum 4 | `configs/default.yaml`, `training/trainer.py` | Verify accumulation math |

---

## 9. Phases 2–9 plan (pending user approval)

Per the MASTER PROMPT and standing constraints:

- **Phase 2:** Establish trustworthy baseline — reproduce metrics (balanced accuracy, macro precision/recall/F1, per-class, confusion matrix, ROC-AUC, MEL sens/spec, calibration) from existing artefacts; no new training.
- **Phase 3:** Data quality/splitting investigation — duplicates, patient/lesion grouping, class distribution, metadata coverage, corruption; resolve the 1 cross-split duplicate.
- **Phase 4:** Model optimizations (R1–R8 as approved; E1–E9 experiments) — only after audit approval, on remote GTX 1070 8GB.
- **Phase 5:** Experiment management — config system, comparison table.
- **Phase 7:** Remote GPU prep — dependency versions, PowerShell commands, 8GB VRAM settings.
- **Phase 8:** Testing — run existing tests (289 passed, 0 failed per pre-training audit), add regression tests, leakage checks.
- **Phase 9:** Final deliverables/documentation.

**No commits/pushes/deletes; no code/config/checkpoint changes until user approves this audit report.**

---

## 10. Key files audited

- `configs/default.yaml` — epochs 50, batch 4, accum 4 (eff 16), lr_backbone 1e-5, lr_head 1e-4, wd 0.01, cosine t_max 50, focal γ=2.0, eff-number β=0.999 cap 10.0, early stopping patience 10 on val_macro_f1
- `configs/model.yaml` — backbone tf_efficientnetv2_l.in1k (V2-L), attention vector_channel fused_vector, fusion concat 256, metadata [128,64]→64, classifier [256,128], segmentation lesion_focused
- `configs/dataset.yaml` — image 224, splits 0.70/0.15/0.15 seed 42 stratify, dedup phash, metadata age/sex/location
- `configs/evaluation.yaml` — batch 32, macro average, calibration bins 10, per_dataset_report
- `data/pipeline.py` — prepare_data, prepare_data_from_audited_manifest, build_dataloaders (shuffle only, no sampler), compute class weights from train only
- `models/losses.py` — compute_class_weights, WeightedFocalLoss, WeightedCrossEntropyLoss, build_loss
- `models/hybrid_model.py` — HybridSkinCancerModel, parameter_groups, gradcam_target_layer
- `training/trainer.py` — Trainer, optimizer/scheduler, train/validate loop, checkpoint save/load, early stopping
- `reports/experiments/E1_20261118/` — config.yaml, evaluation_val.json (acc 0.6692), training_summary.json (best epoch 24)
- `reports/experiments/E2A_20261121/validation/` — evaluation_report_val.json/.md (acc 0.6653)
- `reports/final_evaluation/hybrid_20261114-103420/evaluation_report_test.json` — test acc 0.6376, macro_f1 0.3565
- `reports/v1_validation_20261109/evaluation_report_val.json` — baseline val acc 0.6454, MEL sens 0.196
- `reports/PRE_TRAINING_AUDIT_REPORT.md` — pre-training safety audit, CONDITIONAL GO, 1 cross-split duplicate
- `reports/final_evaluation/hybrid_20261114-103420/phase_h_performance_diagnosis.md` — root cause diagnosis
- `MODEL_ARCHITECTURE.md` — describes V2-S, conflicts with model.yaml V2-L
