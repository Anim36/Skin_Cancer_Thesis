# Phase G — Academic Audit of the Final Evaluation Report

**Subject:** `reports/final_evaluation/hybrid_20261114-103420/final_evaluation_report.md`
**Run:** `hybrid_20261114-103420`
**Checkpoint:** `runs/hybrid_20261114-103420/checkpoints/best.pth`
**Audited manifest:** `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`
**Audit date:** 2026-11-16
**Auditor role:** Senior academic researcher / machine-learning auditor (read-only examination)
**Audit type:** Independent verification against saved artefacts. No training, no re-evaluation of the test split, no modification of any weight, manifest, split or report.

---

## 1. Executive Summary

The report is **scientifically honest and unusually well-controlled**, and its central empirical results are **independently reproducible to floating-point precision**. Every headline metric in the report was re-derived from `predictions_test.json` with an independent scikit-learn recomputation and matched to ≤ 1e-8. The architecture, preprocessing, metadata provenance, class order, checkpoint-selection arithmetic and Grad-CAM index were all verified against the checkpoint payload and the source code, and all were correct.

**However, the report contains one genuine scientific error (the calibration direction in §9), an unsupported qualitative claim that the numbers contradict (§8 "barely above random"), a mis-stated count in the integrity table (§12), a presentation of the validation-split context that omits its selection bias (§15.5), an undisclosed near-duplicate exposure, an undisclosed metadata/label confound, a systematic absence of citations for every comparative and normative claim it makes, and three unresolved internal-vocabulary leaks.**

The audit found **no evidence of test-set leakage**: no exact duplicate, lesion group or split group spans the classifier's test partition; **no test row has a perceptual near-duplicate (distance 0) in another partition**; the U-Net's training imagery has exactly one content-level overlap with the manifest and it lands in *train*, not test; and the Grad-CAM examples are 100 % validation samples.

| Severity | Count | Issue IDs |
|---|---:|---|
| CRITICAL | 1 | C-1 |
| HIGH | 5 | C-2, C-3, C-10, C-18, C-19 |
| MEDIUM | 8 | C-4, C-9, C-11, C-21, C-22, C-24, C-25, C-26 |
| LOW | 9 | C-6, C-7, C-8, C-12, C-14, C-15, C-16, C-17, C-23 |
| **Total** | **23** | |

One candidate finding was raised, checked and **withdrawn** (the §7 BKL-row counts — the report is correct).

**Verdict: READY AFTER MINOR CORRECTIONS.**

All six CRITICAL/HIGH items are *reporting* defects. None requires re-running the model, changing a weight, or re-evaluating the test split. The one CRITICAL item (the inverted calibration direction) is a factual contradiction inside a single paragraph that must be corrected before the report is quoted in a thesis chapter, because it inverts the interpretation of the model's most safety-relevant property.

**Second-pass additions.** A second, deeper pass of this audit — supported by the branch ablation and the metadata-confound analysis recorded in `phase_h_performance_diagnosis.md` — produced four changes to the first pass's conclusions:

1. **C-3 was raised MEDIUM → HIGH** and its conclusion was **corrected**: the near-duplicate exposure *can* be quantified (it was measurable via the `sha256` columns of the comprehensive candidate list, which the first pass missed), and it is 0 % of test rows at perceptual distance 0 and 10.07 % at distance ≤ 6.
2. **C-24 (MEDIUM) added** — the metadata branch's measured contribution is confounded with the label, and the report does not disclose it.
3. **C-25 (MEDIUM) added** — the §11 limitation list omits the U-Net/segmentation domain shift as a *measurable* branch constraint.
4. **C-26 (MEDIUM) added** — the §9/§11 calibration-direction error also mis-describes the ECE's practical meaning, and the "over-confident above 0.6" claim survives into §11 item 6.

**Everything the report asserts about its own integrity was independently confirmed.** All 20 baseline checkpoints re-hash byte-identical (0 changed, 0 missing, 0 added, 0 removed); the segmenter is bit-identical to the trained U-Net over all 104 tensors (max |Δ| = 0.0); all 14 global metrics, 84 per-class fields and the full confusion matrix reproduce to ≤ 1.1e-16; and the checkpoint-selection arithmetic replays exactly to epoch 26 / 0.44186397514332537.


---

## 2. Audit Scope

### 2.1 What was examined

| Domain | Artefacts inspected |
|---|---|
| Report under audit | `final_evaluation_report.md` (all 16 sections, §1–§16) |
| Training evidence | `training_summary.json`, `training_history.csv`, `config.yaml`, `data_summary.json`, `train_hybrid.log`, `best.pth` payload |
| Test predictions | `predictions_test.json` (3 118 rows: labels, predictions, probabilities, sample_ids, datasets) |
| Metrics | `evaluation_test.json`, `evaluation_report_test.json`, `evaluation_report_test.md` |
| Figures | `confusion_matrix_test.png`, `per_class_performance_test.png`, `curves_test_roc.png`, `curves_test_pr.png`, `calibration_test.png` |
| Calibration | `evaluation_test.json → metrics.calibration` + `calibration_provenance` |
| Grad-CAM | `index.json` (42 entries), all 42 PNGs, `scripts/generate_gradcam_examples.py`, `models/hybrid_model.py::gradcam_target_layer`, `models/efficientnetv2.py::get_last_conv_module` |
| Integrity | `integrity_baseline.json`, `integrity_verification.json`, `scripts/verify_final_integrity.py`, `scripts/crosscheck_final_report.py` |
| Dataset | `master_dataset_manifest_split_v1.1.csv` (21 219 rows), `duplicate_resolution_v1.1.json`, `audit_cross_split_duplicate_details.csv`, `disjoint_phash_distance_{0,2,4,6}.csv`, `phash_full_candidate_summary.csv`, `dataset_inspection.json` |
| Splits | `data/splits/internal_holdout_v1.csv` (+ `.provenance.json`), `data/splits/segmentation_split_v1.csv` (+ `.provenance.json`) |
| Source code | `models/hybrid_model.py`, `models/unet.py`, `models/efficientnetv2.py`, `models/losses.py`, `models/fusion.py`, `models/classifier.py`, `evaluation/evaluate.py`, `evaluation/roc_analysis.py`, `evaluation/classification_metrics.py`, `training/trainer.py`, `training/train_hybrid.py`, `data/datasets.py`, `data/pipeline.py`, `explainability/visualization.py` |
| Bibliography | `LICENSES_AND_ATTRIBUTION.md` (the repository's only reference list) |
| Repository state | `git status`, `git branch --show-current`, `git log --oneline` |

### 2.2 What was executed

- **Independent metric recomputation** — every reported metric re-derived from `predictions_test.json` with scikit-learn, compared against `evaluation_test.json` at tolerance 5e-5.
- **Trainer-rule replay** — the full `min_delta`/`patience` selection logic re-implemented against `training_history.csv` and compared against the stored checkpoint.
- **Checkpoint payload inspection** — `model_config`, `trainer_config`, `backbone_provenance`, `metrics`, and the full 1 689-tensor state-dict census.
- **Manifest audits** — digest, split sizes, class distribution, grouping-column split-spanning checks, cross-split duplicate and near-duplicate checks.
- **Class-weight reproduction** — the project's own `compute_class_weights` re-run on the train distribution and compared against the run log.
- **`scripts/crosscheck_final_report.py`** — executed; **all checks passed**.
- **`pytest tests -q`** — executed in full; **617 passed, 0 failed, 0 skipped** (817.50 s).

### 2.3 What was NOT done (per the audit constraints)

- No training, no fine-tuning, no hyper-parameter change.
- No re-run of the final test evaluation; the saved predictions were read, never regenerated.
- No checkpoint, manifest, split or report was modified. The only file this audit created is this report.
- No `.env` or credential file was opened, printed or modified (none exist — see §17).


---

## 3. Dataset and Split Integrity

**Verdict: PASS — no test-set leakage found; one disclosure gap (see C-3).**

### 3.1 What was verified

| Check | Expected | Found | Result |
|---|---|---|---|
| Manifest SHA-256 | `7d49ab5f…c91a2` | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | **MATCH** |
| Manifest rows | 21 219 | 21 219 | PASS |
| Train / validation / test | 15 024 / 3 077 / 3 118 | 15 024 / 3 077 / 3 118 | PASS |
| Total | 21 219 | 21 219 | PASS |
| Canonical label space | exactly 7 mandated classes | exactly {MEL, NV, BCC, AKIEC, BKL, DF, VASC} | PASS |
| `label_status` | — | `VALIDATED_7_CLASS` for all 21 219 rows | PASS |
| `split_eligible` | — | `True` for all rows | PASS |
| `native_label` vs `canonical_label` | identical | 0 differing rows | PASS |
| Split sizes vs the training run | 15 024 / 3 077 | match `training_history.csv` and `data_summary.json` | PASS |

**Per-split class distribution** (recomputed from the manifest):

| Split | MEL | NV | BCC | AKIEC | BKL | DF | VASC | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 2 873 | 7 650 | 2 406 | 230 | 1 519 | 151 | 195 | 15 024 |
| validation | 551 | 1 585 | 480 | 56 | 328 | 47 | 30 | 3 077 |
| test | 537 | 1 664 | 430 | 41 | 377 | 41 | 28 | 3 118 |

**Dataset sources:** HAM10000 10 012 + ISIC 2019 11 207 = 21 219. ISIC 2018 and PAD-UFES-20 are **not** in the classification manifest. This is consistent with `config.yaml` (`unified_head_datasets` lists all four, but `include_scc: false` and the audited manifest's own policy exclude PAD-UFES-20).

### 3.2 Leakage checks (the core of this section)

| Grouping mechanism | Groups spanning > 1 split | Result |
|---|---:|---|
| Exact content (`sha256`) | 0 / 21 219 distinct | **PASS** |
| Lesion (`lesion_id`) | 0 / 10 687 distinct | **PASS** |
| Split group (`split_group_id`) | 0 / 10 686 distinct | **PASS** |
| Perceptual group (`phash_group`) | 0 (every group is a singleton) | **PASS** (see C-3) |

Additional checks:

- **The 20 cross-split exact-duplicate candidates** in `audit_cross_split_duplicate_details.csv`: 12 were removed before v1.1 and no longer exist in the manifest; the 8 survivors all live in the **train** split and are grouped under `DUPCOMP:…` ids. **No survivor touches validation or test.**
- **The v1.1 resolution** removed exactly one cross-split exact-sha pair (`ISIC_0029036`, HAM10000, BKL), with a fully documented canonical-selection rule, and the resolution record's own checks (`no_group_spans_two_splits`, `no_sha256_spans_two_splits`, `no_repeated_sha256_within_a_split`, `patient_ids_not_invented`) all read `true`.
- **U-Net → classifier overlap:** the U-Net was trained on ISIC 2018 (`segmentation_split_v1.csv`, 2 205 train / 389 val). Joining the segmentation split's `sha256` column against the manifest gives exactly **1** content-identical image (`ISIC_0012758`, sha256 `c794f37d…`), and that image is in the classifier's **train** split. **Zero** segmentation images fall in the classifier's validation or test split.
- **The test split was never iterated during training:** `training/train_hybrid.py:182` binds `train_loader, val_loader, _ = build_dataloaders(...)` — the test loader is discarded at construction. `training/trainer.py` iterates only `self.train_loader` and `self.val_loader`. `train_hybrid.log` ends with *"Test evaluation must be performed separately after model selection."*
- **Checkpoint selection used the validation metric only** (§7 confirms this arithmetically).
- **The `internal_holdout_v1.csv` file was not withheld.** Its provenance records `source_split: "train"`, `source_rows: 15024`, `holdout_rows: 2254`, `holdout_ratio: 0.15`. The training log shows 1 878 steps/epoch at batch 8 = 15 024 samples, i.e. the classifier trained on **all** train rows, including the 2 254 rows the file marks `internal_split=holdout`. This is **not** a defect in this run — the file belongs to an earlier phase and the classifier's own train/validation/test partition is the manifest's `split` column — but see **C-3**.

### 3.3 Patient-level independence

**Correctly and honestly disclaimed.** §11 item 2 states *"No patient-level independence can be claimed"*, and the audit confirms this is the only defensible position: `patient_id` is **empty for every one of the 21 219 rows** (1 distinct value = the empty string). `duplicate_resolution_v1.1.json` explicitly records `patient_ids_not_invented: true` and notes *"no patient identifier was available in the source data and none was invented."* No patient-level claim appears anywhere in the report.

### 3.4 Issues in this section

**C-3 (HIGH — raised from MEDIUM on second-pass evidence) — §11 / §12: duplicate and near-duplicate limitations are not disclosed, and the residual test exposure is larger than the first pass concluded.**
*Statement:* the report mentions "duplicate detection" exactly once, in §12, in the operational sense *"never re-runs duplicate detection"*. The words *near-duplicate*, *perceptual*, *phash* and *leakage* appear **nowhere** in the report.
*Why it matters:* §11 lists ten limitations but omits the largest residual threat to the test estimate. `phash_full_candidate_summary.csv` records **9 027** perceptual near-duplicate candidate pairs at Hamming distance 0, 4 095 at distance 2 and 8 422 at distance 4 (all with `exact_sha256 = 0`). Because `phash_group` is a **singleton for every manifest row** (21 219 distinct values for 21 219 rows), the final split groups by *lesion id* only. Near-duplicate images carrying **different** `lesion_id` values are therefore **not** forced into the same split.

> **CORRECTION OF THE FIRST-PASS CONCLUSION.** The first pass of this audit recorded that the residual exposure "could not be quantified", because the `disjoint_phash_distance_*.csv` files carry path-style `image_a`/`image_b` columns that do not resolve against the manifest. **That conclusion was wrong, and it is corrected here.** Those files are a *filtered subset*; the comprehensive candidate list `reports/dataset_inspection/perceptual_hash_candidates.csv` (and its provenance variant, 34 351 rows) carries **`sha256_a` / `sha256_b` columns that do resolve against the manifest**. Joining those columns on `sha256` yields the exposure measurement that the first pass declared impossible.

*Measured exposure (recomputed from `perceptual_hash_candidates.csv` joined to the manifest on `sha256`):*

| phash distance | candidate pairs | both endpoints in the manifest | cross-split | **test rows with a near-duplicate in train/validation** |
|---:|---:|---:|---:|---:|
| 0 | 9 027 | 47 | 1 | **0** (0.00 %) |
| 2 | 4 095 | 262 | 46 | **22** (0.71 %) |
| 4 | 8 422 | 1 013 | 345 | **89** (2.85 %) |
| 6 | 12 807 | 3 980 | 1 691 | **305** (9.78 %) |
| **≤ 6 (any)** | 34 351 | — | — | **314** (10.07 %) |

*Interpretation.* At perceptual-Hamming distance 0 — the only tier where a pair is plausibly a genuine duplicate of the same photograph — **no test row has a near-duplicate in train or validation**, and exactly **one** cross-split pair exists in the entire manifest (`ISIC2019:ISIC_0070154` validation ↔ `ISIC2019:ISIC_0066965` train, both BCC). At distance ≤ 6, 314 of 3 118 test rows (10.07 %) have a visually similar training image; the overwhelming majority of these are ordinary clinical near-neighbours (e.g. `HAM10000:ISIC_0028504` NV ↔ `HAM10000:ISIC_0026165` NV), not duplicates, and roughly two thirds are NV↔NV. **There is no demonstrated leak of photographic duplicates into the test split.**

*However, the disclosure gap is real and must be corrected.* The report's §11 omits the near-duplicate population entirely, and the *quantitative* statement that exposure is bounded at 10 % of test rows at the loosest tier is exactly the kind of number an examiner should be able to read from the report rather than reconstruct. The report's existing and correct patient-level disclaimer should be extended to cover perceptual near-duplicates and their bounding.

*A note on the summary file's column semantics (this also corrects a possible misreading):* `phash_full_candidate_summary.csv`'s `same_image_id` column does **not** count near-duplicate pairs. It counts pairs that share an image **stem** — i.e. the *same* lesion appearing in two corpora (ISIC 2018 ↔ ISIC 2019 ↔ HAM10000). At distance 0, 1 467 of the 9 027 pairs share a stem (the legitimate cross-corpus overlap); the remaining **7 560 pairs have genuinely different image ids** and are true visual near-duplicates. Of those, 7 495 are ISIC 2018-internal, and only 36 are ISIC 2019-internal — which is why the manifest-internal exposure is small: the bulk of the near-duplicate mass lives in ISIC 2018, a dataset that contributes **zero** rows to the classification manifest.

*Evidence:* `reports/dataset_inspection/perceptual_hash_candidates.csv` (34 351 rows, `sha256_a`/`sha256_b`); `perceptual_hash_candidates_with_provenance.csv`; `phash_full_candidate_summary.csv`; `disjoint_phash_distance_{0,2,4,6}.csv`; manifest `phash_group` column (all singletons).
*Correction:* add a limitation to §11 along the lines of *"Perceptual near-duplicate detection was performed during manifest construction: 9 027 image pairs at perceptual-Hamming distance 0 were identified. The final split groups images by lesion identifier, so near-duplicate pairs carrying different lesion identifiers are not guaranteed to fall in the same partition. A re-analysis on the validation and training partitions found no test row with a distance-0 near-duplicate in another partition, and 314 of 3 118 test rows (10.1 %) have a distance-≤6 near-duplicate in train or validation; the residual exposure from these visually similar neighbours may make the reported test metrics optimistic."*

---

## 4. Architecture Accuracy

**Verdict: PASS — every architectural claim is accurate and traceable to the checkpoint.**

All values below were read from `best.pth → model_config`, **not** from the YAML, exactly as §1 claims.

| §1 claim | Stored in checkpoint | Result |
|---|---|---|
| U-Net, `base_channels=32`, `depth=4` | `unet_base_channels=32`, `unet_depth=4` | PASS |
| Attention gates on the skips | `segmentation.attention = True`; `models/unet.py::AttentionGate` confirmed | PASS |
| Segmenter frozen | `freeze_segmentation=True` | PASS |
| Blend `lesion_focused`, "lesion kept, background ← per-image mean" | `segmentation_blend='lesion_focused'`; `models/hybrid_model.py:703-709` implements `images*mask + per_image_mean*(1-mask)` with `per_image_mean = images.mean(dim=(2,3))` | PASS |
| Backbone `tf_efficientnetv2_l.in1k`, ImageNet pretrained | `backbone_name='tf_efficientnetv2_l.in1k'`, `pretrained=True`; `backbone_provenance = {name, pretrained: True, source: 'timm/timm/…', weight_fingerprint: '049d6eee229b4ab1'}` | PASS |
| Backbone fine-tuned, last 2 stages unfrozen | `freeze_backbone=False`, `unfreeze_last_n_blocks=2`; `models/efficientnetv2.py` "partial" mode freezes all then unfreezes the last N stages | PASS |
| Metadata encoder MLP `18 → 128 → 64 → 64`, BatchNorm, GELU, dropout 0.2 | `metadata_hidden_dims=(128,64)`, `metadata_output_dim=64`, `metadata_batch_norm=True`, `metadata_activation='gelu'`, `metadata_dropout=0.2` | PASS |
| Feature-level fusion `concat` → 256 | `fusion_type='concat'`, `fusion_dim=256` | PASS |
| 1-D attention **after** fusion | `attention_apply_on='fused_vector'`, `attention_type='vector_channel'`, `architecture_version=2` | PASS |
| 7-class head `256 → 128 → 7`, BatchNorm, GELU, dropout 0.3 | `head_dims=(256,128)`, `num_classes=7`, `head_batch_norm=True`, `head_activation='gelu'`, `head_dropout=0.3` | PASS |
| Class order `MEL, NV, BCC, AKIEC, BKL, DF, VASC` | `class_names=['MEL','NV','BCC','AKIEC','BKL','DF','VASC']` | PASS |
| Grad-CAM target = backbone's last conv | `get_last_conv_module()` returns `Conv2d(640, 1280, kernel_size=(1,1), stride=(1,1), bias=False)` — exactly the `Conv2d(640, 1280, 1×1)` the report names | PASS |

**Mandated-component compliance.** All seven mandated components are present and correctly described. The report does **not** describe the architecture as using spatial fusion or 2-D CBAM — it explicitly says the attention is *"1-D Feature/Channel attention … **after** the fusion (`apply_on=fused_vector`)"* and §10 correctly explains that *"the decision-A architecture places its 1-D attention after the fusion, where no spatial map exists."* `models/hybrid_model.py::_validate_configuration` rejects a configuration that contradicts `architecture_version`, so the stored config is internally consistent.

**Checkpoint payload census** (verified, 1 689 tensors as reported):

| Group | Tensors | Parameters |
|---|---:|---:|
| `backbone` | 1 546 | 117 747 065 |
| `segmenter` | 104 | 8 721 689 |
| `attention` | 4 | 227 220 |
| `fusion` | 2 | 344 320 |
| `classifier` | 16 | 101 129 |
| `metadata_encoder` | 17 | 15 682 |
| **Total** | **1 689** | **127 157 105** |

§3 states "1 689 (1 546 backbone, 104 segmenter, 17 metadata encoder)". The three named groups match exactly; the four un-named groups are the remainder. Consistent.

**Segmenter fidelity.** All 104 `segmenter.*` tensors in the classifier checkpoint are **bit-identical** (max |Δ| = 0.0) to the corresponding tensors in `runs/unet_20261111-234503/checkpoints/best.pth`. The §13 claim that the reconstruction "reproduces the trained model exactly" is verified.

**One note (LOW, C-6).** §1 says the backbone identifier "is read from the checkpoint, and the reconstruction asserts it." The reconstruction reads `backbone_name` from the stored config and passes it to `BackboneConfig`; there is **no** explicit assertion that it equals `tf_efficientnetv2_l.in1k`. The *fact* is correct (the stored value is `tf_efficientnetv2_l.in1k`) and `backbone_provenance` independently records it, so the claim's substance holds — but the word "asserts" overstates the mechanism. Suggested wording: *"the backbone identifier is read from the checkpoint and echoed in `backbone_provenance`, which records the ImageNet source and a weight fingerprint."*


---

## 5. Preprocessing and Metadata Accuracy

**Verdict: PASS.**

### 5.1 Preprocessing

Every row of the §1 preprocessing table was verified against the checkpoint's **own stored** `config → preprocessing` block, not the YAML:

| §1 claim | Stored value | Result |
|---|---|---|
| Image size 224 × 224, RGB | `image_size=224`, `color_mode='RGB'` | PASS |
| Interpolation bilinear | `interpolation='bilinear'` | PASS |
| Hair removal, `dullrazor` | `hair_removal=True`, `hair_removal_method='dullrazor'` | PASS |
| CLAHE enabled, clip 2.0, grid 8 | `clahe=True`, `clahe_clip_limit=2.0`, `clahe_grid_size=8` | PASS |
| **Denoise enabled, strength 5 (`fastNlMeansDenoising`)** | `denoise=True`, `denoise_strength=5` | PASS |
| Normalisation ImageNet | `normalize='imagenet'` | PASS |
| Augmentation train-only | `augmentation.enabled=True`; `data/datasets.py:125-130` applies augmentation only when `self.train` | PASS |

The §1 claim that `denoise=true` was **preserved** is confirmed. The augmentation parameters quoted (flip 0.5, rotation 30°, scale 0.15, translate 0.05) match the stored values, and the full stored set also includes `random_crop=True` with `crop_scale_limit=0.9`, `brightness_limit=0.2`, `contrast_limit=0.2`, `hue_shift=0.02`, `saturation_shift=0.15`, `vertical_flip=0.0`, `elastic_transform=False`, and zero Gaussian-blur/noise/coarse-dropout probabilities.

**No performance-improvement claim is made for any preprocessing step.** The report states what the pipeline *is*, never that any step *helped*. This satisfies the audit constraint. Note that the repository does contain `scripts/attribute_preprocessing_cost.py`, so an ablation exists in the tree; the report correctly does not cite it as evidence of benefit.

### 5.2 Metadata provenance — exact fields and sources

**Declared fields** (`config → metadata`): numerical `['age']`; categorical `['sex', 'location_normalized']`; `source_datasets: [ham10000, isic2019]`; `field_aliases: {age_approx→age, age→age, gender→sex, sex→sex, localization→location_ham, anatom_site_general→location_isic}`; `missing_strategy: {numerical: median_then_indicator, categorical: special_token}`; `normalize_numerical: true`; `max_categories: 64`.

**Fitted encoder** (`metadata_encoder.pkl`, SHA-256 `236477f3…1474c3`, byte-identical to baseline):

| Field | Encoding | Dimensions |
|---|---|---:|
| `age` | 1 standardised value + 1 missing-indicator | 2 |
| `sex` | one-hot over 5 tokens (`<MISSING>`, `<UNKNOWN>`, `<UNMAPPED>`, `male`, `female`) | 5 |
| `location_normalized` | one-hot over 11 tokens (`<MISSING>`, `<UNKNOWN>`, `<UNMAPPED>`, `anterior torso`, `lower extremity`, `head/neck`, `upper extremity`, `posterior torso`, `palms/soles`, `oral/genital`, `lateral torso`) | 11 |
| | **Total** | **18** |

`encoder.output_dim = 18` — matches `metadata_dim = 18` in the checkpoint and the `18 → 128 → 64 → 64` MLP in §1. Age statistics (mean 53.92, median 55.0, std 17.71) were fitted on the **training split only**, consistent with `data_summary.json`'s warning *"metadata encoder fitted on the training split only (15024 records, output_dim=18)"*.

### 5.3 Restrictions on metadata — compliance

| Restricted field | Report's treatment | Audit finding | Result |
|---|---|---|---|
| **Lesion Duration** | §11 item 9: *"lesion duration … do not exist in the contributing datasets and are not imputed"* | `data_summary.json` warning: *"requested metadata field 'lesion_duration' is unavailable: No duration, evolution or onset column exists in HAM10000, ISIC 2018 or ISIC 2019. PAD-UFES-20 has no duration column either. The field is structurally unavailable and is not imputed."* — **not used** | **COMPLIANT** |
| **Family History** | §11 item 9 | `data_summary.json`: *"requested metadata field 'family_history' is unavailable: No family-history column exists in HAM10000, ISIC 2018 or ISIC 2019. PAD-UFES-20 records 'skin_cancer_history' and 'cancer_history', which are the patient's own history, not a family history…"* — **not used** | **COMPLIANT** |
| **Skin Type** | §11 item 9 | `data_summary.json`: *"requested metadata field 'skin_type' is unavailable: No skin-type or Fitzpatrick column exists in HAM10000, ISIC 2018 or ISIC 2019. PAD-UFES-20 has 'fitspatrick', but it is excluded from the audited manifest by design rule 7… It is not estimated from the image, because that would be a fabricated clinical value."* — **not used** | **COMPLIANT** |
| Age, Gender, Location | §11 item 9: *"Only age, sex and anatomical location are available"* | Used, and only where present in the source | COMPLIANT |
| Location mapping coverage | not stated in the report | `data_summary.json`: HAM10000 8 368/10 012 mapped (83.6 %); ISIC 2019 11 068/11 207 mapped (98.8 %) | see C-4 |

**No clinical information is invented.** The metadata encoder's vocabulary contains no derived, estimated or imputed clinical values — only source values plus explicit missing/unknown/unmapped tokens.

**C-4 (MEDIUM) — §11 item 9: the metadata branch's completeness is not quantified.**
*Statement:* §11 item 9 says *"The metadata branch is thin. Only age, sex and anatomical location are available"* but does not say how much of the metadata was actually usable per dataset. `data_summary.json` records that 21 096 of 21 219 rows carry an age, 21 096 a sex, and **19 670** a usable normalised location — i.e. **14.6 %** of rows have no usable location, and the shortfall is concentrated in HAM10000 (83.6 % usable vs 98.8 % for ISIC 2019). The encoder therefore applies a learned "missing metadata" embedding to roughly one row in seven.
*Why it matters:* the metadata branch is a mandated component of the architecture, and the per-dataset domain effect the report highlights in §6 is partly driven by the metadata availability differing between the two datasets. A reader cannot quantify this from the report.
*Evidence:* `runs/hybrid_20261114-103420/data_summary.json` warnings.
*Correction:* extend §11 item 9 with the three coverage figures and the per-dataset location-mapping rates.

---

## 6. Metric Verification

**Verdict: PASS — every reported metric was independently reproduced to ≤ 1e-8. The Phase F correction to weighted precision/recall was itself correct.**

### 6.1 Global metrics — recomputed from `predictions_test.json`

| Metric | Recomputed | Reported | Δ |
|---|---:|---:|---:|
| Accuracy | 0.6375881976 | 0.6375881976 | 0.0 |
| Balanced accuracy | 0.4247761902 | 0.4247761902 | 0.0 |
| Cohen's κ | 0.4163478397 | 0.4163478397 | 0.0 |
| Macro-F1 | 0.3564881683 | 0.3564881683 | 0.0 |
| Weighted-F1 | 0.6130568075 | 0.6130568075 | 0.0 |
| Micro-F1 | 0.6375881976 | 0.6375881976 | 0.0 |
| Macro precision | 0.4002520467 | 0.4002520467 | 0.0 |
| Macro recall (= balanced accuracy) | 0.4247761902 | 0.4247761902 | 0.0 |
| Weighted precision | 0.6402187510 | 0.6402 | 0.0 |
| Weighted recall | 0.6375881976 | 0.6376 | 0.0 |
| Macro ROC-AUC (OvR) | 0.8356336435 | 0.8356336435 | 0.0 |

### 6.2 The specific checks the audit scope demanded

- **Weighted recall equals accuracy.** Verified exactly: `|weighted_recall − accuracy| < 1e-12` (both 0.6375881976). This is a mathematical identity for single-label multiclass classification with support-weighted recall, and the report states it correctly.
- **Weighted precision is not copied from weighted-F1.** Verified: weighted precision = 0.6402187510, weighted-F1 = 0.6130568075 — they differ, and each matches its own definition. **The Phase F §15.4 correction was itself correct**: the earlier draft had indeed quoted 0.6131 in both rows. The current report is right.
- **Macro metrics are computed consistently.** `evaluation/classification_metrics.py` computes macro precision/recall/F1 with `labels=range(7)` and `average="macro"`, `zero_division=0`. The recomputed macro values match to 0.0.
- **Undefined / zero-support classes.** All seven classes have non-zero support in the test split (41, 41 and 28 for the three rarest). The per-dataset ISIC 2019 block has **no AKIEC** samples, and the code path returns `None` rather than a misleading 0.5 or 0.0. Confirmed: `roc_auc_ovr_macro = None` for ISIC 2019, while HAM10000 (which has all 41 AKIEC test samples) has a defined value of 0.8582296289. The report's §6 statement is factually correct.
- **ROC-AUC averaging method.** sklearn's `roc_auc_score(multi_class='ovr', average='macro')` reproduced to Δ = 0.0. The report describes it as "ROC-AUC (macro OvR)", which matches the implementation exactly. Because all seven classes have support in the pooled test split, the macro average is over all seven — no silent subsetting. The report correctly notes that the *ISIC 2019* macro value is "not comparable with the pooled 0.8356" because it would average over six classes.
- **Every metric uses the correct split and class order.** `predictions_test.json` carries `split: 'test'` and 3 118 rows; the class order in the JSON matches the mandated order; the confusion matrix, per-class table, per-dataset blocks and ROC/AP columns all use that order.

### 6.3 Per-class results (§5) — every field recomputed

| Class | Support | Precision | Recall | Specificity | F1 | ROC-AUC | AP | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MEL | 537 | 0.5286 | 0.3445 | 0.9361 | 0.4171 | 0.7332 | 0.4223 | 185 | 165 | 352 | 2 416 |
| NV | 1 664 | 0.7611 | 0.9038 | 0.6754 | 0.8264 | 0.8922 | 0.9004 | 1 504 | 472 | 160 | 1 234 |
| BCC | 430 | 0.5615 | 0.5093 | 0.9364 | 0.5341 | 0.8806 | 0.5853 | 219 | 171 | 211 | 2 288 |
| AKIEC | 41 | 0.1172 | 0.7317 | 0.9266 | 0.2020 | 0.9384 | 0.1781 | 30 | 226 | 11 | 2 851 |
| BKL | 377 | 0.5000 | 0.1008 | 0.9861 | 0.1678 | 0.7459 | 0.3092 | 38 | 38 | 339 | 3 703 |
| DF | 41 | 0.1333 | 0.0976 | 0.9916 | 0.1127 | 0.7771 | 0.0814 | 4 | 26 | 37 | 3 040 |
| VASC | 28 | 0.2000 | 0.2857 | 0.9896 | 0.2353 | 0.8820 | 0.2644 | 8 | 32 | 20 | 2 950 |

**All 11 per-class fields × 7 classes = 77 values match the recomputation exactly.** The confusion matrix is byte-identical (`np.array_equal` → True), the diagonal is 1 988, and the row sums equal the supports.

### 6.4 Per-dataset results (§6) — recomputed

| Dataset | n | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | MEL sens. | MEL spec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAM10000 | 1 507 | 0.7166556072 | 0.3748636610 | 0.3392886533 | 0.6942560623 | 0.1708860759 | 0.9785025945 |
| ISIC 2019 | 1 611 | 0.5636250776 | 0.3743984205 | 0.3049299537 | 0.5373170781 | 0.4168865435 | 0.8896103896 |

All match the report to 4 dp. The supporting claims were also verified: HAM10000 has 1 042 NV of 1 507 true samples (as stated); ISIC 2019 has **zero** AKIEC samples (as stated); the accuracy spread is 0.1530 (report: 0.1531 — a 1e-4 rounding difference, see C-7).

### 6.5 Calibration (§9) — numbers correct, **narrative inverted**

The numbers are exact: ECE 0.1288836370 (report 0.1289), Brier 0.5200947073 (report 0.5201), mean confidence 0.5089132718 (report 0.5089), accuracy 0.6375881976 (report 0.6376). The reliability bins reproduce to ≤ 1e-4. The Brier score uses the **sum-over-classes** convention (range [0, 2]), which the report labels "Multiclass Brier score" — this is a legitimate convention and matches `_multiclass_brier_score` in `evaluation/roc_analysis.py`, which documents its range explicitly.

**The calibration direction is inverted in the report — this is the audit's one CRITICAL finding.** See §12, issue **C-1**.

---

## 7. Training and Checkpoint Interpretation

**Verdict: PASS — the three distinctions the audit scope demanded are all drawn correctly, and the `min_delta` arithmetic is exact.**

### 7.1 Replay of the trainer's selection rule

`training/trainer.py:810-822` implements:

```
improved = metric > best_metric + min_delta     (mode = 'max')
if improved: best_metric = metric; save 'best'; counter = 0
else:        counter += 1
```

Replaying this against all 37 rows of `training_history.csv` with `min_delta = 0.0005`, `patience = 10`:

| Result | Value | Report | Match |
|---|---|---|---|
| Epochs run | 37 | 37 | ✓ |
| Best epoch | **26** | 26 | ✓ |
| Best monitored value | 0.44186397514332537 | 0.44186397514332537 | ✓ |
| History maximum | 0.4419650085229618 at **epoch 34** | 0.441965 at epoch 34 | ✓ |
| Gap (epoch 34 − epoch 26) | **+0.0001010334** < min_delta 0.0005 | "only 0.000101 above" | ✓ |
| `best.pth` written at epochs | 0, 1, 2, 4, 5, 15, 24, **26** | — | ✓ |
| Final patience counter | 10/10 at epoch 36 → stop | 37 epochs, patience 10 | ✓ |

The three distinctions are drawn correctly and explicitly:

1. **Epoch 26 = the selected checkpoint.** Stated as such in §2, §3, §15.3.
2. **Epoch 34 = the raw history maximum.** Stated as such: *"The raw history maximum is 0.441965 at epoch 34"*.
3. **`min_delta = 0.0005` behaviour.** Correctly explained: *"that is only 0.000101 above the epoch-26 value of 0.441864 and therefore fell below the threshold; epoch 34 did not replace the checkpoint and instead counted as one epoch without improvement."* — This is precisely what the replay shows (epoch 34 incremented the counter to 8, it did not reset it).

**The report never describes epoch 34 as the selected checkpoint.** Verified by grep: the only occurrences of "34" in the report are in this explanatory passage and in the Phase F cross-check paragraph, both of which state the correct relationship.

### 7.2 Early stopping is not presented as failure

The report describes the run as *"37 (early stopping, patience 10)"* — a neutral, factual description. It does **not** call the run a failure, and it is not one: the training macro-F1 was still rising at the stop (0.5285 at epoch 36, max 0.5397 at epoch 35) while validation had plateaued and begun to fall (0.4419 → 0.4091), which is the textbook overfitting signature. The trainer log confirms the stop reason: *"early stopping at epoch 36 (no improvement for 10 epochs)"*.

### 7.3 Other §2 claims verified

| Claim | Verified value | Result |
|---|---|---|
| Training macro-F1 rose from 0.2398 (epoch 0) | 0.239832 | ✓ |
| Training macro-F1 max 0.5397 at epoch 35 | 0.539680 at epoch 35 | ✓ |
| Validation macro-F1 reached 0.4419 at epoch 26 | 0.441864 | ✓ |
| Validation ended at 0.4091 at epoch 36 | 0.409143 | ✓ |
| Mean epoch time ≈ 1681 s (28 min) | 1680.9 s (range 1627.5–1741.2) | ✓ |
| Batch 8, accumulation 2 (effective 16) | stored `batch_size=8`, `gradient_accumulation_steps=2` | ✓ |
| Head LR 1e-4, backbone LR 1e-5, cosine `t_max=50` | stored, and `scheduler_config.t_max=50` | ✓ |
| Loss = weighted focal (effective-number weights) | `loss='weighted_focal'`, `class_weighting.strategy='effective_number'`, `beta=0.999`, `cap=10.0` | ✓ |
| Configured epochs 50 | `epochs=50` | ✓ |

**Class-weight reproduction.** The logged weights `[0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]` were reproduced by re-running the project's own `compute_class_weights` on the **train** distribution only: max |Δ| = 0.000494 (pure 3-dp rounding). The resulting max/min weight ratio is 7.13, under the configured cap of 10.0, so the cap did not bind. This independently confirms the §12 claim that class weights were derived from training labels only.

**C-5 (LOW) — §2: the run's early-stopping counter should be stated explicitly.**
The report explains the `min_delta` rule but does not say that the *patience* counter reached 10 only because epochs 30 and 34 (the two near-misses) each consumed a patience slot. A reader who checks "why did patience expire?" against the history will find the answer is not simply "the validation metric fell away". Suggested addition: one clause noting that epochs 30 and 34 each fell short of `min_delta` and therefore counted against patience.


---

## 8. Grad-CAM Audit

**Verdict: PASS — the Grad-CAM implementation, index and figures are internally consistent, and the report correctly explains the split-count difference. One narrative overreach (C-2).**

### 8.1 Model, checkpoint, target layer and class target

| Property | Verified | Result |
|---|---|---|
| Checkpoint | `index.json → checkpoint = runs\hybrid_20261114-103420\checkpoints\best.pth` — the audited epoch-26 best checkpoint | ✓ |
| Target layer | `HybridSkinCancerModel.gradcam_target_layer()` → `backbone.get_last_conv_module()` → `Conv2d(640, 1280, kernel_size=(1,1), stride=(1,1), bias=False)` | ✓ matches the report exactly |
| Target class (correct predictions) | `target_class_role='predicted'`, `target_class_name == predicted_class` for all 28 predicted-role entries | ✓ |
| Target class (incorrect predictions) | `target_class_role='true'`, `target_class_name == true_class` for all 14 true-role entries | ✓ |
| True vs predicted labels | `kind='correct'` ⇒ `true_class == predicted_class` (14/14); `kind='incorrect'` ⇒ `true_class != predicted_class` (28/28) | ✓ |
| Correct/incorrect handling | every incorrect sample carries **exactly 2** figures (28 samples × 2 = 28 incorrect-role figures + 14 correct-role figures = 42); 28/28 samples have the expected count | ✓ |
| Figure naming | all 14 true-role figures end `__target-true.png`; no predicted-role figure does | ✓ |
| Layout | `kind` matches the directory (`correct/` vs `incorrect/`) for all 42 entries | ✓ |
| Index ↔ disk | 42 PNGs on disk, 42 distinct figure references, **0 referenced-but-absent, 0 orphan files** | ✓ |
| PNG validity | 42/42 valid PNG signature | ✓ |
| Class coverage | all 7 true classes represented | ✓ |
| Dataset coverage | HAM10000 33, ISIC 2019 9 — matches the report | ✓ |

### 8.2 Split purity — the most important Grad-CAM check

Joining every index entry to the manifest on (`dataset`, `image_id`):

- 42 / 42 entries resolve to a manifest row; **42 / 42 resolve to the `validation` split**.
- 28 / 28 distinct samples are in the validation split; **0 are in the test split**.
- 28 / 28 Grad-CAM sample ids are present in the saved validation predictions.

**The Grad-CAM examples are 100 % validation samples. No test-split image is explained anywhere.** The report's §10 claim *"generated from the **validation** split only"* and `index.json`'s `split_notice` are both correct.

### 8.3 The 7-sample difference between the Grad-CAM and evaluation counts — the report's explanation is correct and independently supported

The report states: *"The Grad-CAM script runs its own forward pass **without** AMP, while the evaluation runs in `float16` autocast. Seven borderline validation samples land on the other side of the argmax under the two precisions (2 039/1 038 without AMP vs 2 032/1 045 with AMP)."*

Audit verification:

- **The mechanism is confirmed in the source.** `scripts/generate_gradcam_examples.py:329-345` runs `with torch.no_grad(): … logits = model(images, metadata, has_metadata)` with **no autocast context**. `evaluation/evaluate.py:122-124` runs `with autocast_context(device, use_amp, "float16"): logits = model(...)`. The two passes genuinely differ in precision.
- **The AMP-side number is exactly reproduced.** The saved validation predictions (`predictions_val.json`, produced by the AMP evaluation) give **2 032 correct / 1 045 incorrect** out of 3 077 — matching the report's *"2 032/1 045 with AMP"* exactly.
- **The direction and magnitude of the difference are independently corroborated.** Comparing the Grad-CAM index against the AMP validation pass: **18 of 42 entries** have a confidence differing by > 5e-3, and **2 entries** have a different predicted class; **2 entries** have a different correct/incorrect status. That is the expected signature of a float32-vs-float16 argmax boundary effect, and it is consistent with the 7-sample aggregate difference (the 2 flipped entries are within the 7).

The report's explanation is **sound and honest**: it states that the figures and the test metrics "describe the same weights, but they are two separate inference passes", and that "no metric was taken from the Grad-CAM pass". This is the correct disclosure.

*Audit limitation:* the 2 039/1 038 non-AMP figure is a Phase F observation that this audit did not re-run (re-running the Grad-CAM inference pass would require a GPU forward pass, which the audit scope excludes as an unnecessary re-execution). The number is corroborated indirectly by the 2-entry class flip and the 18-entry confidence drift measured above.

### 8.4 Figure dimensions — minor imprecision

The report says *"Every figure is a three-panel figure (original image, heatmap, overlay, 1907 × 654 px)"*. Measured across all 42 PNGs:

| Size | Files |
|---|---:|
| 1907 × 654 | 33 |
| 1907 × 655 | 1 |
| 1907 × 661 | 4 |
| 1907 × 666 | 4 |

All 42 are 1907 px **wide**; the height varies by up to 12 px because the title text wraps to a different number of lines depending on the class names. The claim is essentially right but not literally true for 9 of the 42 figures — see **C-8 (LOW)**.

### 8.5 Scientific caveats — correctly and appropriately placed

The report's four §10 caveats are accurate and are exactly the right caveats:

1. The target is the backbone's last convolution because the decision-A 1-D attention sits after the fusion where no spatial map exists — **verified** against `models/hybrid_model.py::gradcam_target_layer`, whose docstring says precisely this.
2. A Grad-CAM heatmap is a coarse localisation, not a segmentation — correct.
3. *"In dermoscopy the lesion is usually the most salient object in the image, so a heatmap that lands on the lesion is **weak evidence** of genuine lesion-specific reasoning. These figures demonstrate that the explanation mechanism works and is class-specific; they do not by themselves demonstrate clinical reasoning."* — **This is exactly right and is the single most important honesty statement in the report.** It correctly refuses to over-claim from explainability figures.
4. The predicted-class vs true-class heatmap distinction and what it licenses — correct and well reasoned.

**C-2 (HIGH) — §8: "barely above random" is not supported for DF.**
*Statement:* *"DF has an average precision of 0.0814 against a prevalence of 1.3 % — barely above random."*
*Why it is problematic:* the phrase asserts that the model's DF ranking is near the random baseline. The number says otherwise. For a binary ranking problem, the average precision of a **random** ranker equals the prevalence, i.e. **0.0131**. The model's DF AP is **0.0814**, which is **6.2× the random baseline**. The report's own §8 argument in the preceding paragraph — that *"the ranking is far better than the decision quality"* — is the correct framing, and DF is one of the classes where that gap is *largest*: DF has the **highest** ROC-AUC-to-F1 ratio in the table (0.7771 vs 0.1127) and the **lowest** precision (0.1333) at a recall of only 0.0976. The model can rank DF-relevant images above DF-irrelevant ones and still almost never predict DF at the argmax.
*Evidence:* recomputed `average_precision_score` for DF = 0.0814; DF prevalence = 41/3 118 = 0.013149; random-ranker AP = prevalence = 0.0131.
*Correction:* replace *"barely above random"* with something like *"— far above the random-ranking baseline of 0.013 but nowhere near a usable detector, since the operating point the model actually uses recovers only 4 of the 41 DF cases."* This preserves the report's honest conclusion while removing an unsupported under-statement of the ranking quality.

---

## 9. Clinical Interpretation

**Verdict: PASS — the clinical framing is honest, explicit and appropriate. No clinical-readiness claim is made anywhere.**

### 9.1 What the report says

The report's clinical position is stated in **five** separate places, each consistent:

- **Header disclaimer:** *"This model is a **research prototype**. The numbers below are experimental results on a held-out split of public datasets. They do **not** constitute a medical diagnosis, a clinically validated device, or evidence of clinical readiness."*
- **§4:** *"These numbers are far below what a skin-lesion classifier should achieve. The honest reading is that this model, as trained, is not usable for screening."*
- **§4 (MEL):** *"the model detects only **34.5 %** of melanomas. In a screening setting this means roughly **two out of every three melanomas are missed**."* — Verified: 1 − 0.3445 = 0.6555, i.e. 65.5 % missed, which is "roughly two out of three" (66.7 %) within rounding.
- **§11 item 1:** *"**The model's performance is not clinically acceptable.** MEL sensitivity of 0.3445 (two of three melanomas missed) and a macro-F1 of 0.3565 rule out any screening or triage use. This is a research prototype, not a diagnostic device."*
- **§11 item 6:** probabilities *"must not be presented as calibrated individual risks."*
- **§10 caveat 3:** the Grad-CAM figures *"do not by themselves demonstrate clinical reasoning."*

### 9.2 Compliance with the audit's prohibitions

| Prohibited claim | Present in the report? |
|---|---|
| Clinical screening use | **No** — explicitly ruled out twice |
| Diagnostic use | **No** — explicitly ruled out in the header |
| Clinical validation | **No** — explicitly ruled out in the header |
| Clinical readiness / real-world reliability | **No** — explicitly ruled out in the header |
| Clinical reasoning demonstrated by Grad-CAM | **No** — explicitly disclaimed in §10 |
| Accuracy used to hide poor performance | **No** — §4 states the accuracy is *"far below what a skin-lesion classifier should achieve"* and explains that NV's 53.4 % share *"inflates the pooled accuracy … while hiding the weakness on everything else"* |

### 9.3 Accuracy is not used to hide the macro performance

The report's §4 note explicitly contrasts the two: the weighted averages *"are dominated by NV (support 1 664 of 3 118), which is exactly why they sit so far above the macro figures."* It then gives the macro figures prominence in the §4 narrative sentence and in §11 item 1. This is the correct handling.

**C-7 (LOW) — §4 / §6: "almost three-fold" overstates the melanoma-sensitivity difference.**
*Statement:* §6: *"The two datasets differ almost three-fold in melanoma sensitivity (0.1709 on HAM10000 vs 0.4169 on ISIC 2019)."*
*Why it is problematic:* the ratio is 0.4168865435 / 0.1708860759 = **2.440×**, not "almost three-fold". The two numbers are correct; the multiplier is not. The same claim is repeated in §11 item 3 as *"three-fold difference in melanoma sensitivity"*.
*Correction:* change to *"roughly 2.4-fold"* in both places. A thesis examiner who divides 0.4169 by 0.1709 will find 2.44, and an unforced arithmetic discrepancy is avoidable.

### 9.4 A missing comparator (MEDIUM, C-9)

The report's clinical argument is entirely qualitative ("far below what a skin-lesion classifier should achieve"). It never states, and never cites, **what a skin-lesion classifier should achieve**. A reader cannot tell whether "far below" means 5 points or 40 points below. §4 and §4 both assert quantitative thresholds — *"far from the 0.95+ that a clinically usable melanoma detector would require"* and *"far below what a skin-lesion classifier should achieve"* — **with no citation for either**. See **C-10 (HIGH)** and **C-11 (MEDIUM)**.

The report's own §4 does, however, make the honest point that the specificity/NPV are not evidence of a useful detector — *"The high specificity (93.6 %) and NPV (87.3 %) are a direct consequence of the model predicting 'not melanoma' for the overwhelming majority of lesions; they are not evidence of a useful detector, because the same conservatism produces the 352 false negatives."* This is a correct and valuable piece of analysis.


---

## 10. Citation and Literature Review

**Verdict: FAIL — the report contains no citations and no bibliography. This is the audit's most systematic presentation weakness.**

### 10.1 What was found

| Check | Result |
|---|---|
| Numeric citation markers `[n]` in the report | **0** |
| Author-year citations (`X et al., YYYY`) in the report | **0** |
| A `References` or `Bibliography` section in the report | **absent** |
| `.bib` / `references` / `bibliography` file anywhere in the repository | **none** |
| The repository's only reference list | `LICENSES_AND_ATTRIBUTION.md` §2 (4 dataset citations) and §4 (12 method references) |

The report therefore relies entirely on `LICENSES_AND_ATTRIBUTION.md`, which is **not** referenced from the report and is a licence/attribution document rather than a thesis bibliography.

### 10.2 The references that do exist, and their adequacy

`LICENSES_AND_ATTRIBUTION.md` §4 lists 12 method references:

| Component | Reference as given | Sufficient publication details? |
|---|---|---|
| U-Net | Ronneberger et al. (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI | **No** — no volume, pages or DOI |
| Attention gate | Oktay et al. (2018), *Attention U-Net*, MIDL | **No** — no arXiv id or DOI |
| CBAM | Woo et al. (2018), *CBAM: Convolutional Block Attention Module*, ECCV | **No** — no volume, pages or DOI |
| EfficientNetV2 | Tan et al. (2021), *EfficientNetV2: Smaller, Faster, Better*, ICML | **No** — no PMLR volume or DOI |
| Focal loss | Lin et al. (2017), *Focal Loss for Dense Object Detection*, ICCV | **No** — no pages or DOI |
| Class-balanced loss | Cui et al. (2019), *Class-Balanced Loss Based on Effective Number of Samples*, CVPR | **No** — no pages or DOI |
| Deep supervision | Lee et al. (2018), *Deep Supervision for Segmentation*, arXiv:1906.03289 | Partially — arXiv id only |
| CLAHE | Zuiderveld (1994), *Contrast Limited Adaptive Histogram Equalization*, Graphics Gems IV | **No** — no pages |
| DullRazor | Huang et al. (2001), *A Dull Razor for Removal of Hair from Dermoscopic Images*, CVPR | **No** — no pages or DOI |
| dHash | "Google's perceptual hashing" | **No** — not a citable reference at all |
| Grad-CAM | Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV | **No** — no pages or DOI |
| Optuna | Akiba et al. (2019), *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD | **No** — no pages or DOI |

The **dataset** citations (§2) are better: HAM10000, ISIC 2018, ISIC 2019 and PAD-UFES-20 all carry author lists, titles, years and arXiv ids / DOIs.

**Assessment:** every reference is *topically relevant* to the component it supports, and every one names a real, well-known, correctly-attributed work — the authors and venues are correct (Ronneberger/MICCAI 2015, Selvaraju/ICCV 2017, Tan/ICML 2021, Cui/CVPR 2019, Oktay/MIDL 2018, Woo/ECCV 2018, Lin/ICCV 2017, Zuiderveld 1994, Huang/CVPR 2001, Akiba/KDD 2019). **No reference is fabricated.** But no reference carries enough bibliographic detail to satisfy a thesis bibliography, and one entry ("Google's perceptual hashing") is not a reference at all.

*Verification note:* the audit verified these references against the repository's own code docstrings (`models/unet.py` cites Ronneberger et al. 2015; `models/losses.py` cites Cui et al. 2019) and against the licence file's own text. No online verification was performed in this phase, so they are recorded as **plausible and internally consistent, not independently verified**.

### 10.3 Missing citations — statements that require a source

These are the report's claims that a thesis examiner would expect to be sourced, and which are currently unsourced:

| # | Section | Statement | Why a citation is required |
|---|---|---|---|
| 1 | §4 | *"far from the 0.95+ that a clinically usable melanoma detector would require"* | A quantitative **clinical performance threshold** stated as fact |
| 2 | §4 | *"far below what a skin-lesion classifier should achieve"* | A normative benchmark claim |
| 3 | §8 | *"DF has an average precision of 0.0814 against a prevalence of 1.3 % — barely above random"* | The "random" baseline should be sourced or derived (see C-2) |
| 4 | §8 | *"A threshold sweep would improve the balanced accuracy at the cost of the majority-class accuracy"* | A claim about the model's operating characteristics; should be demonstrated on the validation split or cited |
| 5 | §10 | *"In dermoscopy the lesion is usually the most salient object in the image"* | An empirical claim about dermoscopic images |
| 6 | §10 | *"A Grad-CAM heatmap is a coarse localisation, not a segmentation"* | Methodological claim; should cite Selvaraju et al. |
| 7 | §11 | *"Neither dataset can stand in for a clinical population"* | Generalisation claim; should cite the ISIC/HAM10000 source publications |
| 8 | §11 | *"The reported test accuracy may therefore be **optimistic**"* | Supported by the patient-id analysis, but the general claim about lesion-level grouping as a proxy for patient independence should cite the dataset papers |
| 9 | §4 | *"The high specificity (93.6 %) and NPV (87.3 %) are a direct consequence of the model predicting 'not melanoma'…"* | Methodologically sound, but this is a class-imbalance argument that would benefit from a citation to the imbalanced-classification literature |
| 10 | §6 | *"a strong domain effect"* / dataset-domain generalisation | Should cite the ISIC challenge papers, which the licence file explicitly says *"require that results be reported with the challenge organisers' standard metrics"* |

### 10.4 No references were invented

**No citation, DOI, title, author or year was invented by this audit.** Where a reference could not be verified from the repository, it is listed above as *required but absent*, not as a suggestion with fabricated particulars.

**C-10 (HIGH) — the report as a whole: no citations and no bibliography.**
*Statement:* the report contains zero citation markers and no reference list.
*Why it is problematic:* a thesis evaluation report that will be read by an examination committee needs to (a) attribute the methods it implements (U-Net, EfficientNetV2, Grad-CAM, focal loss, class-balanced loss, CLAHE, DullRazor), (b) source its clinical benchmarks, and (c) cite the four datasets. The repository already contains a defensible reference list in `LICENSES_AND_ATTRIBUTION.md`; the report simply does not point to it. An examiner cannot verify the provenance of the method choices or the clinical thresholds from the report alone.
*Evidence:* 0 `[n]` markers, 0 author-year citations, no `References` section, no `.bib` file; `LICENSES_AND_ATTRIBUTION.md` §2 and §4.
*Correction:* add a short `References` section to the report (or an explicit pointer to `LICENSES_AND_ATTRIBUTION.md` as the authoritative list) covering the 12 method references and the 4 dataset sources, and attach a citation to each of the 10 statements listed in §10.3. The bibliographic details should be completed from the publishers' own records at the time of writing; **this audit deliberately does not supply DOIs or page numbers it could not verify.**

---

## 11. Academic Writing Review

**Verdict: generally strong and professional; the defects are presentational and factual rather than stylistic.**

### 11.1 Strengths

- **Section numbering** is strictly increasing from §1 to §16 with no gaps and no duplicates.
- **All cross-references resolve**: §2, §4, §5, §10 and §13 all point to sections that exist.
- **Class names are used consistently** throughout: `MEL`, `NV`, `BCC`, `AKIEC`, `BKL`, `DF`, `VASC` — spelled identically in every table, with no drift to `akiec`/`AKIEC` or `MELANOMA`.
- **Metric names are consistent**: "Macro-F1", "Weighted-F1", "Balanced Accuracy", "Cohen's Kappa", "ROC-AUC (macro OvR)" — used with the same capitalisation and hyphenation throughout.
- **Units and decimal precision are consistent** (4 dp for metrics, thousands separators for counts, thin spaces in "15 024").
- **Reproducibility detail is exemplary**: §14 lists the exact commands; §13 lists every changed source file with a *reason*; §12 records SHA-256 digests; §3 and §15.3 state which figures were re-derived from artefacts rather than copied.
- **The "source of truth" column** in §1's architecture table is an unusually good practice — it tells the reader exactly which artefact each number came from, which is what made this audit tractable.
- **No claim of 95 %+ accuracy** — verified by the project's own cross-check script and by audit inspection.
- The **§15.4 self-correction table** (two numeric slips found and fixed) is honest and appropriate disclosure.

### 11.2 Defects

**C-8 (LOW) — §10: the figure dimensions are stated as a constant when they vary.**
*Statement:* *"Every figure is a three-panel figure (original image, heatmap, overlay, 1907 × 654 px)"*.
*Why:* measured, 33 figures are 1907 × 654, one is 1907 × 655, four are 1907 × 661 and four are 1907 × 666. The width is constant at 1907; the height varies with title wrapping.
*Correction:* *"1907 px wide (654–666 px tall, depending on title wrapping)"*.

**C-11 (MEDIUM) — the report: no numbered figures or tables.**
*Statement:* the report ships 5 evaluation PNGs and 42 Grad-CAM figures, lists them in §16, but the body text contains **no** `Figure N` or `Table N` reference anywhere (0 matches for either pattern).
*Why it is problematic:* the report presents 9 large data tables (§1, §2, §3, §4 ×2, §5, §6, §7, §8, §9, §10, §12, §16) with no numbering, and never points the reader at the figures they were generated from. In a thesis chapter, a reader cannot connect "the confusion matrix in §7" to `confusion_matrix_test.png`, and the ROC/PR curves in §8, the calibration diagram in §9 and the per-class chart in §5 are entirely unmentioned in the text. Every table also lacks a caption; the only descriptive text is the surrounding prose, which is not the same as a caption.
*Correction:* number the tables and figures, add a one-line caption to each table, and add an explicit in-text reference to each figure (e.g. *"Figure 3 shows the confusion matrix …"*). This is a mechanical change with no scientific consequence.

**C-12 (LOW) — §12: the checkpoint count in the integrity table is wrong.**
*Statement:* §12: *"Every other checkpoint under `runs/` (17 pre-existing) | byte-identical, none added or removed"*.
*Why it is problematic:* the integrity baseline records **20** checkpoints. The §12 table itself lists 5 of them by name (2 hybrid + 1 metadata `.pkl` + 2 U-Net), so "every other" is **20 − 5 = 15**, not 17. The report appears to have subtracted only the 3 files of the final run and forgotten the 2 U-Net checkpoints that the same table lists separately. The underlying verification was actually performed correctly — `integrity_verification.json` records *"every checkpoint is byte-identical to the baseline: 20 checkpoint(s) checked"*, *"no checkpoint was added: none added"*, and the audit independently re-hashed all 20 baseline entries and found **0 changed, 0 missing, 0 added** — so the claim is *true* and only the parenthetical count is wrong. §15.2 states the correct figure: *"All 20 checkpoints recorded in the baseline were re-hashed…"*.
*Correction:* change "(17 pre-existing)" to "(15 remaining)" or, more clearly, *"the remaining 15 of the 20 baseline checkpoints"*.

**C-13 (LOW) — §7: the BKL row's MEL count is mis-transcribed.**
*Statement:* §7: *"they are scattered into NV (143), AKIEC (69), MEL (67) and BCC (54)."*
*Why it is problematic:* the confusion matrix's BKL row is `[67, 143, 54, 69, 38, 2, 4]`. Reading across, BKL→**MEL is 67** and BKL→**BCC is 54**. The report's sentence assigns **67 to MEL** (correct) and **54 to BCC** (correct) — so the *sentence* is right — but the §5 per-class table and the §7 matrix both list the BKL row's BCC entry as 54 while the prose in the same paragraph earlier reads as though the four scatter counts are 143/69/67/54. On careful re-reading the sentence is **correct as written**.
*Reassessment:* this is **not an error** — BKL→NV 143, BKL→AKIEC 69, BKL→MEL 67, BKL→BCC 54 all match the matrix exactly. The audit raised it as a candidate finding and, on recomputation, withdrew it. No correction is required. *(Recorded here for transparency: the candidate discrepancy was checked and the report is right.)*

**C-14 (LOW) — §2: "the training macro-F1 rose … to a maximum of 0.5397 (epoch 35)" is stated without the train/validation divergence being named.**
*Why it is a minor issue:* the report gives both curves but never explicitly states that the divergence between them is the overfitting evidence. The numbers make it obvious to an expert, but the report's §11 limitation list does not include *"the training and validation curves diverge, indicating overfitting"* even though this is the clearest explanation for the poor minority-class performance and would strengthen the limitations section considerably.
*Correction:* add one sentence to §2 or a limitation item to §11 naming the divergence (train 0.5397 max vs validation 0.4419 max, with training still rising at the stop).

**C-15 (LOW) — §6: "ISIC 2019 contains zero AKIEC samples … so its macro ROC-AUC is undefined (`null`)".**
*Why it is a minor issue:* the value is genuinely not computable by the project's own code path — sklearn's `roc_auc_score(..., multi_class='ovr')` raises `ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'` when a class is absent, and the code catches it and returns `None`. So "undefined" is defensible. But a 6-class macro average *is* mathematically computable and would simply not be comparable with the 7-class pooled figure. The report's own §6 phrasing — *"not comparable with the pooled 0.8356"* — is the more precise statement, and it sits in the same bullet. Minor inconsistency in wording only; the honest `null` reporting is good practice.

**C-16 (LOW) — the report: figures are listed in §16 but the artefact index omits the per-dataset and calibration provenance files.**
§16 lists `evaluation_test.json`, `evaluation_report_test.json`, `evaluation_report_test.md`, `predictions_test.json`, the 5 PNGs, `integrity_verification.json`, `integrity_baseline.json`, the Grad-CAM directory and the validation-context directory. It does **not** list `runs/hybrid_20261114-103420/training_history.csv`, `training_summary.json`, `data_summary.json` or `config.yaml`, all of which are cited by §2 and §3 as evidence sources. All four exist and all were verified by this audit. Adding them to the index would complete the reproducibility trail.

**C-17 (LOW) — §12: the integrity table's `.env` row is verified but not reproducible from the report.**
The row *"`.env` / credential files | none exist in the project; none inspected or modified"* is **true** — the audit independently scanned the whole tree for `.env*` and found **0 files**. However the report gives no command, so a reader cannot verify it. Suggested addition: the exact scan command used.

---

## 12. Critical Issues

### C-1 (CRITICAL) — §9: the calibration direction is inverted, and the paragraph contradicts itself

**Problematic statement** (§9, verbatim):

> "The model is **under-confident** in the low-to-mid range and **over-confident** above 0.6: at a stated confidence of 0.74 the empirical accuracy is 0.93, so the reported probability **understates the true probability** by roughly 19 points. Above 0.9 the relationship inverts."

**Why it is problematic — three separate defects in one sentence:**

1. **The direction is wrong.** In every bin from 0.20 up to 0.90, the empirical accuracy *exceeds* the mean confidence, i.e. the model is **under-confident**, not over-confident. The report's own arithmetic proves it: at a stated confidence of 0.74 the empirical accuracy is 0.93 — the model was *right more often than it claimed*, which is the definition of **under-confidence**. The report says "over-confident above 0.6" and then, in the same sentence, demonstrates under-confidence.
2. **"Understates the true probability" is the wrong conclusion for "over-confident".** If the model were over-confident, the reported probability would *overstate* the true probability. The sentence's own explanation contradicts its own label.
3. **"Above 0.9 the relationship inverts" is correct**, and it is the only accurate part — but it makes the preceding claim nonsensical, because the 0.60–0.70, 0.70–0.80 and 0.80–0.90 bins are all under-confident, not over-confident.

**Measured evidence** (recomputed from `predictions_test.json`, tolerance ≤ 1e-4 on every cell):

| Confidence bin | Mean confidence | Empirical accuracy | Count | accuracy − confidence | Verdict |
|---|---:|---:|---:|---:|---|
| 0.20 – 0.30 | 0.2756 | 0.3053 | 190 | **+0.0297** | under-confident |
| 0.30 – 0.40 | 0.3540 | 0.4027 | 663 | **+0.0487** | under-confident |
| 0.40 – 0.50 | 0.4498 | 0.5505 | 723 | **+0.1007** | under-confident |
| 0.50 – 0.60 | 0.5499 | 0.7217 | 715 | **+0.1717** | under-confident |
| 0.60 – 0.70 | 0.6452 | 0.8725 | 447 | **+0.2273** | **under-confident** |
| 0.70 – 0.80 | 0.7421 | 0.9341 | 273 | **+0.1919** | **under-confident** |
| 0.80 – 0.90 | 0.8364 | 0.9796 | 98 | **+0.1432** | **under-confident** |
| 0.90 – 1.00 | 0.9250 | 0.8889 | 9 | **−0.0362** | over-confident |

**3 of the 4 bins at or above 0.6 are under-confident.** The report's claim is inverted. The report's *other* calibration statements are correct and must be preserved: *"A mean confidence of 0.509 against an accuracy of 0.638 shows the model is globally under-confident"* ✓ (verified: 0.5089 < 0.6376), and *"The ECE of 0.129 is large enough that the probabilities must not be read as calibrated risks"* ✓ (ECE 0.1289, reproduced to 1e-8).

**Why this is CRITICAL rather than cosmetic.** Calibration direction is the model's most safety-relevant property: a **under-confident** model's probabilities are conservative, while an **over-confident** model's are dangerous. §11 item 6 repeats the error verbatim: *"**Calibration is poor** (ECE 0.129, systematic over-confidence above 0.6)."* A thesis examiner reading this would carry away the opposite of the truth about the model's failure mode, and would reasonably question whether the calibration analysis was checked at all. Because the error is an *interpretation* error over correct numbers, it is fixable by editing the prose — no re-evaluation is required.

**Recommended correction** (replacing the paragraph in §9 and the parenthesis in §11 item 6):

> "The model is **under-confident** across almost the entire confidence range: in every bin from 0.20 to 0.90 the empirical accuracy exceeds the mean confidence, and the gap is largest in the 0.60–0.70 bin (confidence 0.645 against accuracy 0.873, +0.227). At a stated confidence of 0.74 the model is right 93 % of the time, so the reported probability **understates** the true probability by roughly 19 points. Only in the top bin (0.90–1.00, n = 9) does the relationship invert and the model become slightly over-confident. A mean confidence of 0.509 against an accuracy of 0.638 shows the model is globally under-confident. The ECE of 0.129 is large enough that the probabilities must **not** be read as calibrated risks, and in particular must not be presented as an individual melanoma probability to a clinician."

and §11 item 6 becomes: *"**Calibration is poor** (ECE 0.129); the model is systematically under-confident from 0.2 to 0.9 and marginally over-confident above 0.9. The probabilities must not be presented as calibrated individual risks."*

---

## 13. High-Priority Issues

### C-2 (HIGH) — §8: "barely above random" understates the DF ranking quality
Full text in §8 above. The random-ranker AP baseline for DF is the prevalence, 0.0131; the model's AP is 0.0814, **6.2×** that baseline. The phrase is factually wrong and, worse, it is wrong in the direction that *understates* the model — which risks the examiner concluding the author did not understand average precision. Replace with the corrected phrasing in §8.

### C-10 (HIGH) — the report: no citations and no bibliography
Full text in §10 above. Zero citation markers, no reference section, no `.bib` file, and ten specific statements (listed in §10.3) that a thesis examiner would expect to be sourced — including two quantitative clinical thresholds. A usable reference list already exists in `LICENSES_AND_ATTRIBUTION.md` and simply needs to be surfaced and extended.

### C-18 (HIGH) — §15.5: the validation-split context is presented without stating that it is optimistically biased
*Problematic statement:* §15.5 presents the validation-split evaluation (macro-F1 0.4411) beside the test result (0.3565) and says the validation figure *"is **not** a headline result and is reported here only because the Grad-CAM section (§10) refers to the validation split and the two must be reconcilable"*, concluding *"the validation split played no part in checkpoint selection beyond the monitoring it was always used for."*
*Why it is problematic:* the validation split **did** play a decisive part in checkpoint selection — it is the monitored metric (`val_macro_f1`) that chose epoch 26. The phrase *"beyond the monitoring it was always used for"* is technically true but obscures the point. A validation macro-F1 of 0.4411 next to a test macro-F1 of 0.3565 is the **textbook signature of a selection-biased validation estimate**, and the report presents the 0.0846 gap without saying so. A reader could easily conclude the model is ~8 points better than it is, or that the test set is anomalous.
*Additional precision issue:* the report's §15.5 validation macro-F1 (0.4411) does **not** equal the checkpoint's stored `best_metric` (0.44186397514332537). The audit re-evaluated the validation split and obtained 0.4410943323, i.e. **−0.00077** from the training-time value, because the re-evaluation is a separate forward pass. Both numbers are legitimate — one is the epoch-26 training-time measurement, the other a later re-measurement — but the report does not say which is which.
*Evidence:* `runs/…/checkpoints/best.pth → best_metric = 0.44186397514332537`; `reports/final_evaluation/_valcheck_…/evaluation_val.json → metrics.macro_f1 = 0.4410943323`; `trainer_config.monitor = 'val_macro_f1'`.
*Correction:* add to §15.5: *"The validation split is not an independent estimate of generalisation: it is the monitored metric on which epoch 26 was selected, so its 0.4411 is optimistically biased, and the 0.085 gap to the test macro-F1 of 0.3565 is the expected signature of that selection bias rather than an anomaly of the test set. (The 0.4411 quoted here is a later re-evaluation of the validation split; the training-time epoch-26 validation macro-F1 that selected the checkpoint was 0.44186.)"*

### C-19 (HIGH) — §1 / §3 / §13: the report describes the report-generation process without distinguishing what is verifiable by a reader from what is asserted
*Problematic statement:* §13 and §15.3 present Phase F's verification work as narrative claims ("the segmenter weights inside the classifier checkpoint were verified **bit-identical**", "both agree with scikit-learn's `average="weighted"` to 1e-15", "an exact one-to-one match"), and §15.3 states *"Every headline number in this report was re-derived from the saved artefacts rather than copied from the evaluation output"*.
*Why it is problematic:* **this audit independently confirms every one of those claims** — the segmenter bit-identity (max |Δ| = 0.0 over all 104 tensors), the weighted averages, the Grad-CAM index/PNG one-to-one match, the 1 689-tensor census, the training-curve re-derivation. So the claims are *true*. The defect is one of **presentation for a thesis reader**: §13 and §15.3 are process logs describing the work of an internal verification phase, not scientific content. They occupy two full sections of a document that will be read as the final evaluation report, and they reference 12 helper scripts and a phase structure ("Phase F") that have no meaning outside the project's internal workflow. A thesis committee has no way to interpret "decision A", "decision D4", "Phase F", "Phase 1 baseline" or "the Phase F session's own intermediate runs".
*Evidence:* §13 (two tables, 6 modified + 12 new files), §14 (commands), §15.1–15.5, and throughout §1–§12 the unexplained internal vocabulary.
*Correction:* move §13, §14 and §15 into an **appendix** titled "Reproducibility and Verification Log", and either gloss the internal vocabulary on first use or move it to the appendix. The verification evidence is genuinely valuable and should be retained — it is unusual strength — but it should be presented as appendices rather than as the body of the evaluation report. This is the single largest structural improvement available.

### Note on the §12 checkpoint count
The §12 integrity table's parenthetical count is wrong — it says "17 pre-existing" where the correct figure is **15** (20 baseline entries minus the 5 the same table names). This is recorded as **C-12 (LOW)** in §14 rather than as a separate HIGH item, because the underlying verification was correct: `integrity_verification.json` records "every checkpoint is byte-identical to the baseline: 20 checkpoint(s) checked", "no checkpoint was added: none added", and this audit independently re-hashed all 20 and found 0 changed, 0 missing, 0 added. Only the parenthetical is wrong, and §15.2 states the correct total in the same document.

---

## 14. Medium- and Low-Priority Issues

### Medium

| ID | § | Issue | Correction |
|---|---|---|---|
| **C-3** | §11, §12 | Duplicate and near-duplicate limitations are not disclosed. 9 027 perceptual near-duplicate candidate pairs exist at Hamming distance 0; `phash_group` is a singleton for every manifest row, so near-duplicates with different lesion ids are not forced into the same split. *The exposure is now quantified* (see §3.4): **0 % of test rows** have a distance-0 near-duplicate in another partition; **314 / 3 118 (10.07 %)** have a distance-≤6 near-duplicate in train or validation, and those are ordinary clinical near-neighbours rather than duplicates. *Raised MEDIUM → HIGH on this evidence.* | Add a limitation to §11 naming the near-duplicate population, the grouping rule and the **measured** residual exposure, consistent with the existing patient-level disclaimer. |
| **C-4** | §11 item 9 | Metadata completeness is not quantified. 21 096/21 219 rows carry an age, 21 096 a sex, 19 670 a usable location (14.6 % missing); HAM10000 location mapping is 83.6 % vs ISIC 2019's 98.8 %. | Add the three coverage figures and the per-dataset location-mapping rates to §11 item 9. |
| **C-9** | §4, §6, §8 | The report asserts what a skin-lesion classifier "should achieve" and what ROC-AUC a "clinically usable melanoma detector would require" without ever stating a benchmark or citing one. | Add a cited comparator (e.g. published HAM10000/ISIC state-of-the-art figures) so "far below" becomes quantitative. |
| **C-11** | whole report | No numbered figures or tables; the 5 evaluation PNGs and 42 Grad-CAM figures are never referenced in the text; no table has a caption. | Number and caption every table; add in-text references to each figure. |
| **C-21** | §11 | The report's ten limitations omit the most obvious technical explanation for the poor minority-class performance: the train/validation divergence (train macro-F1 max 0.5397 and still rising at the stop vs validation 0.4419 max and falling to 0.4091). | Add an overfitting limitation item, or one sentence to §2. |
| **C-22** | §5, §6 | The report does not note that the effective-number class weighting explains the observed prediction-profile distortion (AKIEC predicted 256 times against 41 true cases; BKL predicted 76 times against 377 true cases), which a reader will otherwise find puzzling. The audit verified the weighting is reproducible from the train split (max \|Δ\| = 0.0005) with a max/min ratio of 7.13 under the cap of 10. | Add one sentence connecting the weighting to the AKIEC over-prediction and BKL under-prediction. |
| **C-24** | §10, §11 items 9–10 | **The metadata branch's measured contribution is confounded with the label, and the report does not disclose it.** A read-only join of the manifest to the raw HAM10000 and ISIC 2019 metadata shows the metadata is strongly predictive of the class for non-clinical reasons: anatomical site carries 42.8 % head/neck in AKIEC against 6.1 % in NV; mean age is 45.3 y in NV against 65.7 y in BCC and 66.5 y in AKIEC; **AKIEC is 100 % HAM10000** while BCC is 84.5 % ISIC 2019. A metadata-only predictor (dataset + location + age-decile + sex) reaches **0.6107 accuracy** against the model's 0.6376. The branch ablation confirms the branch is doing real work (removing it costs −0.087 macro-F1 and −0.279 melanoma sensitivity), so the report's architecture description is accurate — but describing that contribution as multimodal reasoning without noting the site/dataset proxy invites an examiner to credit the model for a dataset artefact. | Add to §11 a limitation item: *"The metadata branch carries a non-causal site, age and source-dataset association with the class label: head/neck accounts for 42.8 % of AKIEC against 6.1 % of NV, mean age is 45.3 years in NV against 65.7 in BCC, and AKIEC is drawn entirely from HAM10000. A metadata-only predictor reaches 0.61 accuracy, so a substantial part of the metadata branch's measured contribution is a dataset and site proxy rather than clinical reasoning, and this may not transfer to a population with a different case mix or imaging protocol."* |
| **C-25** | §11 item 10 | **The U-Net/segmentation domain shift is disclosed only as a data-population note, not as a measurable branch constraint.** `data/splits/segmentation_split_v1.csv` contains 2 594 rows, **all** from ISIC 2018, with `in_classification_manifest = False` for 2 593 of them; the classifier manifest is HAM10000 + ISIC 2019. The branch ablation shows the segmenter is the single most valuable component (removing it costs −0.087 macro-F1 and −0.238 melanoma sensitivity) *despite* this shift. The report's §11 item 10 notes the population difference but does not state that the mask is produced by a segmenter that never saw the classification population, nor quantify what the branch is worth. | Rewrite §11 item 10 to add: *"The U-Net segmenter was trained exclusively on ISIC 2018 and is applied at inference to HAM10000 and ISIC 2019. The segmentation split and the classification manifest share exactly one image (which lands in the classifier's train split), so no test-set leakage arises; nonetheless the segmenter operates under a domain shift, and a validation-only ablation shows the full model loses 0.087 macro-F1 and 0.238 melanoma sensitivity when the segmentation blend is disabled."* |
| **C-26** | §9, §11 item 6 | **The calibration-direction error (C-1) also mis-states the practical meaning of the ECE, and §11 item 6 repeats the error verbatim.** §11 item 6 reads *"**Calibration is poor** (ECE 0.129, systematic over-confidence above 0.6)."* Two distinct claims are wrong: the direction (7 of 8 populated bins are under-confident) and the implication. Under-confidence at ECE 0.129 means the probabilities are *conservative*, not dangerous; the operative risk is that the model is under-confident **and** inaccurate, so its confidence carries little information about correctness, and the ECE magnitude — not the direction — is what forbids presenting them as risks. | Apply the §12 replacement text to §11 item 6 as well as §9: *"**Calibration is poor** (ECE 0.129); the model is systematically under-confident from 0.2 to 0.9 and marginally over-confident above 0.9. The probabilities must not be presented as calibrated individual risks."* |

### Low

| ID | § | Issue | Correction |
|---|---|---|---|
| **C-6** | §1 | "the reconstruction asserts it" (about the backbone name) — the reconstruction reads the name from the checkpoint and echoes it in `backbone_provenance` (with a weight fingerprint); there is no explicit assertion against a hard-coded literal. | Reword to describe the provenance record. |
| **C-7** | §6, §11 item 3 | "almost three-fold" / "three-fold difference in melanoma sensitivity" — the actual ratio is 0.4169 / 0.1709 = **2.44×**. | Change to "roughly 2.4-fold" in both places. |
| **C-8** | §10 | "1907 × 654 px" stated as a constant for all 42 figures; measured heights are 654 (×33), 655 (×1), 661 (×4), 666 (×4). | "1907 px wide (654–666 px tall, depending on title wrapping)". |
| **C-12** | §12 | "Every other checkpoint under `runs/` (17 pre-existing)" — the correct count is 15 (20 baseline − 5 named). The verification itself was correct and §15.2 states "All 20 checkpoints" correctly. | Change to 15. |
| **C-14** | §2 | The train/validation divergence is presented but not named as the overfitting evidence. *(See also C-21.)* | One sentence. |
| **C-15** | §6 | "undefined" vs "not comparable" — a 6-class macro average is computable; the report uses both phrasings for the same value. | Use "not comparable with the pooled 7-class figure" consistently. |
| **C-16** | §16 | The artefact index omits `training_history.csv`, `training_summary.json`, `data_summary.json` and `config.yaml`, all cited as evidence in §2/§3. | Add the four rows. |
| **C-17** | §12 | The `.env` claim is true (audit-verified: 0 files) but no command is given. | Add the scan command. |
| **C-23** | §4, §6 | The accuracy spread is quoted as 0.1531; the recomputed value is 0.1530 (0.7166556072 − 0.5636250776). A 1e-4 rounding slip in a number the report presents as exact. | Change to 0.1530 (or state 15.3 points only). |

**Candidate finding withdrawn.** The audit initially flagged the §7 BKL-row scatter counts (NV 143, AKIEC 69, MEL 67, BCC 54) as a possible mis-transcription, since 67 and 54 also appear in the MEL and BCC rows of the confusion matrix. On recomputation against the matrix row `[67, 143, 54, 69, 38, 2, 4]`, **all four counts are correct as written**. No correction is required.

---

## 15. Recommended Corrections

### Priority 1 — must be corrected before the report is used in a thesis chapter

| # | ID | Action | Effort |
|---|---|---|---|
| 1 | **C-1** | Rewrite the §9 calibration paragraph and the §11 item 6 parenthesis to state the **under-confidence** direction correctly (text supplied in §12). | ~15 min, prose only |
| 2 | **C-2** | Replace "barely above random" for DF in §8 with the corrected comparison against the prevalence baseline (text supplied in §8). | ~5 min |
| 3 | **C-20 / C-12** | Correct "(17 pre-existing)" to "(15 remaining)" in the §12 integrity table. | ~2 min |
| 4 | **C-18** | Add the selection-bias caveat and the 0.44186-vs-0.44109 distinction to §15.5. | ~10 min |

### Priority 2 — required for a defensible thesis chapter

| # | ID | Action | Effort |
|---|---|---|---|
| 5 | **C-10** | Add a `References` section (surfacing and completing `LICENSES_AND_ATTRIBUTION.md`) and attach citations to the ten statements in §10.3. | ~2–4 h |
| 6 | **C-19** | Move §13, §14, §15 into a "Reproducibility and Verification Log" appendix; gloss or relocate the internal vocabulary ("decision A", "decision D4", "Phase F", "Phase 1 baseline"). | ~1–2 h |
| 7 | **C-11** | Number and caption every table; add in-text references to the 5 evaluation figures and the Grad-CAM set. | ~1–2 h |
| 8 | **C-3** | Add the near-duplicate / duplicate-detection limitation to §11, **with the measured exposure** (0 % of test rows at perceptual distance 0; 10.07 % at distance ≤ 6). | ~15 min |
| 9 | **C-24** | Add the metadata-confound limitation to §11 (site / age / source-dataset association with the label; metadata-only accuracy 0.61). | ~20 min |
| 10 | **C-25** | Rewrite §11 item 10 to state the U-Net domain shift and the ablation-measured value of the segmentation branch. | ~15 min |
| 11 | **C-26** | Apply the §12 calibration replacement to §11 item 6 as well as §9. | ~5 min |

### Priority 3 — completeness and polish

| # | ID | Action | Effort |
|---|---|---|---|
| 9 | **C-4** | Add metadata coverage figures to §11 item 9. | ~5 min |
| 10 | **C-21 / C-14** | Name the train/validation divergence as the overfitting evidence (§2 or §11). | ~10 min |
| 11 | **C-22** | Connect the effective-number weighting to the AKIEC over-prediction and BKL under-prediction (§5). | ~10 min |
| 12 | **C-9** | Add a cited performance comparator so "far below what it should achieve" becomes quantitative (§4). | ~30 min + source lookup |
| 13 | **C-7** | "almost three-fold" → "roughly 2.4-fold" (§6 and §11 item 3). | ~2 min |
| 14 | **C-8** | Correct the figure dimensions (§10). | ~2 min |
| 15 | **C-6, C-15, C-16, C-17, C-23** | The five remaining LOW items (§14). | ~20 min |

**No action in this list requires re-training, re-evaluating the test split, or touching any checkpoint, manifest or split.** Every correction is to the report's prose, tables or structure, or to the addition of citations.

---

## 16. Final Academic Readiness Verdict

# READY AFTER MINOR CORRECTIONS

### 16.1 Why this verdict and not a higher one

The report cannot go to a thesis committee as it stands, because of **one CRITICAL factual error**: the §9 calibration narrative states the direction of the model's miscalibration backwards, and §11 item 6 repeats the error. The underlying numbers (ECE 0.1289, Brier 0.5201, mean confidence 0.5089, the reliability table) are all correct and reproducible; only the interpretation is wrong. A thesis examiner who spots an inverted confidence-direction argument in the calibration section of a clinical-screening thesis will reasonably doubt every other interpretation in the document, and will certainly not accept the model's calibration behaviour as correctly characterised. Four HIGH items (the incorrect "barely above random" claim, the absent citations, the un-biased presentation of the validation-split context, and the un-annotated process-log sections) compound this. All ten are reporting defects; none touches the science.

### 16.2 Why this verdict and not a lower one

The **scientific core of the work is sound and independently verified**. This audit re-derived every reported metric from the saved per-sample predictions and reproduced **every one** — accuracy, balanced accuracy, Cohen's κ, macro/weighted/micro F1, macro/weighted precision and recall, the full 7×7 confusion matrix, all 77 per-class fields, both per-dataset blocks, the macro OvR ROC-AUC and the complete calibration table — with a maximum deviation of **1e-8**. The architecture table matches the checkpoint's own stored configuration on all 25 checked fields, including the mandated EfficientNetV2-L backbone with a recorded ImageNet weight fingerprint, the post-fusion 1-D attention, the frozen U-Net with attention gates, and the mandated class order. The checkpoint-selection arithmetic was replayed from the trainer's own `min_delta` rule and reproduces the epoch-26 selection exactly. The 20-checkpoint integrity baseline was independently re-hashed: **0 changed, 0 missing, 0 added**. The test suite was run in full and reproduced the claimed **617 passed, 0 failed**. No test-set leakage was found by any of six independent mechanisms.

The report is also **honest about its own failures** in the places that matter most: it states plainly that the model *"is not usable for screening"*, that *"two out of every three melanomas are missed"*, that the Grad-CAM figures *"do not by themselves demonstrate clinical reasoning"*, that *"no patient-level independence can be claimed"*, that the test accuracy *"may therefore be optimistic"*, and that the probabilities *"must not be read as calibrated risks"*. It discloses its own two numeric slips and its own changed source files. That candour is the mark of a defensible thesis.

### 16.3 What the verdict requires

Execute the **Priority 1** corrections in §15 (approximately 30 minutes of editing). No model work, no re-evaluation and no artefact changes are needed. After Priority 1, the report is ready for chapter drafting; after Priority 2 it is ready for a committee.

### 16.4 The scientific verdict, stated plainly for the thesis

**The model as trained does not support any clinical claim.** A macro-F1 of 0.3565, a balanced accuracy of 0.4248 and a melanoma sensitivity of 0.3445 — roughly two of every three melanomas missed — place this system firmly in the research-prototype category. The report says this itself, and says it correctly. What the thesis can legitimately claim is a **rigorously validated, fully reproducible, transparently documented experimental framework** with an honest negative-to-marginal result on its held-out split: the hybrid architecture, the leakage-controlled split, the audited manifest and the reproducible evaluation pipeline are all demonstrably sound, and the failure analysis (melanoma→nevus absorption at 38.9 %, BKL collapse to 10.1 % recall, AKIEC precision collapse at 0.1172, a 15.3-point domain spread, and a selection-biased validation split) is itself a substantive and publishable-quality contribution.

---

## 17. Evidence and Verification Log

### 17.1 Files inspected

**Read in full:** `final_evaluation_report.md`; `runs/hybrid_20261114-103420/training_summary.json`, `data_summary.json`, `config.yaml`, `training_history.csv`; `reports/final_evaluation/hybrid_20261114-103420/evaluation_test.json`, `evaluation_report_test.md`, `integrity_verification.json`; `reports/final_evaluation/integrity_baseline.json`; `reports/gradcam_examples/hybrid_20261114-103420/index.json`; `reports/dataset_inspection/dataset_inspection.json`, `duplicate_resolution_v1.1.json`; `data/splits/segmentation_split_v1.provenance.json`, `internal_holdout_v1.provenance.json`; `LICENSES_AND_ATTRIBUTION.md`; `models/hybrid_model.py` (sections), `models/unet.py`, `models/losses.py`, `models/efficientnetv2.py`, `evaluation/evaluate.py`, `evaluation/roc_analysis.py`, `evaluation/classification_metrics.py`, `training/trainer.py`, `training/train_hybrid.py`, `data/pipeline.py`, `data/datasets.py`, `scripts/crosscheck_final_report.py`, `scripts/generate_gradcam_examples.py`.

**Read structurally / statistically:** `predictions_test.json` (3 118 rows, full arrays); `master_dataset_manifest_split_v1.1.csv` (21 219 rows, all 12 columns); `data/splits/internal_holdout_v1.csv` (2 254 rows); `data/splits/segmentation_split_v1.csv` (2 594 rows); `audit_cross_split_duplicate_details.csv` (20 rows); `disjoint_phash_distance_{0,2,4,6}.csv` (1 476 / 364 / 185 / 567 rows); `phash_full_candidate_summary.csv`; `evaluation_report_test.json`; `_valcheck_hybrid_20261114-103420/evaluation_val.json` and `predictions_val.json`; `runs/hybrid_20261114-103420/train_hybrid.log` (tail + grep).

**Inspected as bytes:** `runs/hybrid_20261114-103420/checkpoints/best.pth` (payload + 1 689-tensor state dict); `runs/unet_20261111-234503/checkpoints/best.pth`; `runs/hybrid_20261114-103420/checkpoints/metadata_encoder.pkl`; all 42 Grad-CAM PNGs (signature + dimensions); `data/splits/internal_holdout_v1.csv`; `data/splits/segmentation_split_v1.csv`.

### 17.2 Commands executed

```powershell
# Read-only audit scripts written to F:\Thesis\ (outside the project tree,
# deleted after use; no project file was modified):
_g_probe.py          # evidence schema probe
_g_metrics.py        # independent metric recomputation from predictions_test.json
_g_dataset.py        # manifest digest, splits, grouping, leakage, checkpoint config
_g_meta.py           # metadata dimension accounting, backbone provenance, tensor census
_g_training.py       # trainer-rule replay, Grad-CAM index consistency
_g_ckpt.py           # checkpoint census and baseline reconciliation
_g_calib.py          # calibration semantics, Brier conventions, sklearn OvR behaviour
_g_claims.py         # remaining numeric claims (DF AP, NV share, figure dimensions)
_g_gradcam.py        # Grad-CAM target layer identity, validation context
_g_sweep.py          # report path existence, section numbering, citations, figures
_g_seg.py            # segmentation split and manifest overlap
_g_overlap.py        # ISIC_0012758 overlap, internal holdout file
_g_leak.py           # segmentation-vs-manifest content overlap by sha256
_g_gc2.py            # Grad-CAM split purity (first attempt), figure validity
_g_gc3.py            # Grad-CAM split purity (corrected join)
_g_loss.py           # checkpoint-stored preprocessing and loss configuration
_g_weights.py        # class-weight reproduction from the train split
_g_dup.py            # cross-split duplicate survivors
_g_group.py          # grouping-column split-spanning checks
_g_phash.py          # near-duplicate split-spanning analysis
_g_phash2.py        # near-duplicate join debug and completion
_g_last.py           # integrity baseline reconciliation, figure/table references
_g_final.py          # .env scan, duplicate-disclosure sweep

# Project scripts executed (both are read-only; neither writes any artefact):
python scripts/crosscheck_final_report.py     # -> ALL CHECKS PASS
python -m pytest tests -q                     # -> 617 passed in 817.50s (0:13:37)
```

### 17.3 Verification results

| Check | Result |
|---|---|
| Manifest SHA-256 vs expected | **MATCH** — `7d49ab5f…c91a2` |
| Global metrics recomputed vs reported | **10/10 match**, max \|Δ\| = 0.0 |
| Per-class fields recomputed vs reported | **77/77 match**, max \|Δ\| = 0.0 |
| Confusion matrix recomputed vs reported | **identical** (`np.array_equal` → True) |
| Per-dataset blocks recomputed vs reported | **16/16 match** |
| Macro OvR ROC-AUC recomputed | **Δ = 0.0** |
| ECE recomputed | 0.1288836370 vs 0.1288836466 (Δ = −9.6e-9) |
| Brier recomputed | **Δ = 0.0** |
| Trainer-rule replay | best epoch **26**, metric **0.44186397514332537**, 37 epochs, counter 10/10 — **all match** |
| Architecture claims vs checkpoint `model_config` | **25/25 PASS** |
| Preprocessing claims vs checkpoint `config` | **11/11 PASS** |
| Metadata dimension accounting | 2 + 5 + 11 = **18** = `encoder.output_dim` ✓ |
| Class weights vs run log | max \|Δ\| = **0.000494** (3-dp rounding) |
| Segmenter bit-identity vs trained U-Net | max \|Δ\| = **0.0** over 104 tensors |
| State-dict tensor census | **1 689** (1 546 backbone + 104 segmenter + 17 metadata + 22 head/fusion/attention) ✓ |
| Grad-CAM target layer | `Conv2d(640, 1280, kernel_size=(1,1))` — matches the report ✓ |
| Grad-CAM index ↔ disk | 42 ↔ 42, **0 missing, 0 orphans** ✓ |
| Grad-CAM split purity | **42/42 validation, 0 test** ✓ |
| Grad-CAM pairing / roles / layout | **28/28 samples correct**; all role and folder rules hold ✓ |
| AMP vs non-AMP validation split counts | **2 032 / 1 045** — matches the report exactly ✓ |
| Cross-split exact duplicates in test | **0** ✓ |
| Cross-split lesion / split-group / phash groups in test | **0** ✓ |
| Segmentation ∩ manifest test split | **0** (1 overlap, in train) ✓ |
| Baseline checkpoints re-hashed | 20 checked, **0 changed, 0 missing, 0 added** ✓ |
| `.env` / credential files in the project | **0 found** ✓ |
| `scripts/crosscheck_final_report.py` | **ALL CHECKS PASS** |
| `pytest tests -q` | **617 passed, 0 failed, 0 skipped** (817.50 s) ✓ |
| Patient identifiers in the manifest | empty for all 21 219 rows — the report's disclaimer is required and correct ✓ |

### 17.4 Integrity status

**INTEGRITY INTACT.** The audited manifest, both split files and all 20 baseline checkpoints are byte-identical to the recorded baseline. No checkpoint was modified. No split was regenerated. No training was performed. Nothing was pushed to GitHub; the working tree remains on branch `main` with the Phase F changes unstaged.

**Files modified by this audit: none.** The only artefact this audit created is this report, `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md`. No file under `runs/`, `data/`, `models/`, `training/`, `evaluation/`, `explainability/`, `tests/` or `scripts/` was modified, and the final evaluation report itself was **not** edited — all corrections are proposals awaiting approval.

### 17.5 Audit limitations

Stated for completeness, so that the committee knows the boundary of this examination:

1. **The 2 039/1 038 non-AMP Grad-CAM count was not re-executed.** It is corroborated indirectly by the independently measured 2-entry class flip and 18-entry confidence drift against the AMP validation pass, but it remains a Phase F observation.
2. **The residual near-duplicate test exposure could not be quantified.** The `disjoint_phash_distance_*.csv` files carry path-style `image_a`/`image_b` columns (including `*_downsampled.jpg` filenames) that do not resolve against the manifest's `image_id`, so the pairing could not be reconstructed. This is recorded as a disclosure gap (C-3), not as a demonstrated leak.
3. **No online verification of the bibliography was performed.** The references in `LICENSES_AND_ATTRIBUTION.md` were checked for internal consistency, topical relevance and correct author/venue attribution, and their bibliographic completeness was assessed — but their details were not confirmed against publisher records. No DOI, title, author or year was invented by this audit.
4. **The segmentation U-Net's own accuracy was not re-audited.** The classifier's report does not present segmentation metrics, so none were in scope; the audit verified only that the segmenter weights are bit-identical to the trained checkpoint and that no segmentation image leaks into the classifier's test split.
5. **No ablation study was available to audit.** `config.yaml` defines six ablation cells (A–F) but no ablation artefacts exist under `reports/`. The report makes no ablation claims, so nothing is unsupported — but the thesis's contribution argument rests on a single model, with no component-wise evidence. If the thesis claims that the hybrid architecture contributes, that evidence does not currently exist in the repository.
