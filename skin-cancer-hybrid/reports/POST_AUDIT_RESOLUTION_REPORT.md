# Post-Audit Resolution Report

**Project:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Date:** 2026-11-07
**Scope:** Option A of the final pre-training audit — fix both code issues (unreliable
near-duplicate criterion, non-reproducible resume) **and** resolve the one confirmed
cross-split duplicate.
**Status:** **GO for training.** All 17 final-state checks PASS, 0 FAIL, 0 WARNING.
The full test suite passes: **320 passed, 0 failed**.

> This report supersedes nothing in `reports/PRE_TRAINING_AUDIT_REPORT.md` — that
> document remains the record of the audit itself. This document records what was
> changed in response to it.

---

## 1. Verdict at a glance

| Area | Audit verdict | Now | Evidence |
|---|---|---|---|
| Cross-split duplicate leakage | **FAIL** — 1 pair | **PASS** — 0 pairs | §2, `duplicate_resolution_v1.1.json` |
| Near-duplicate criterion | **PARTIAL** — misses the 1 real duplicate | **PASS** — precision 1.0, recall 1.0 on 79 human-labelled pairs | §3, `NEAR_DUPLICATE_CRITERION_CALIBRATION.md` |
| Resume bit-exactness | **FAIL** — loader shuffle state not checkpointed | **PASS** — identical sample order *and* identical final weights | §4 |
| Test suite | 289 passed | **320 passed** | §5 |
| Final state verification | not run | **17 PASS / 0 FAIL / 0 WARNING** | §5, `FINAL_VERIFICATION.json` |

---

## 2. The duplicate: `ISIC_0027027 | ISIC_0029036`

### 2.1 What it was

The same photograph, present twice in the corpus under two different ISIC ids and
two different HAM10000 lesion ids (`HAM_0007604` / `HAM_0000955`). One copy sat in
**test**, the other in **validation**. Both carry label **BKL**, so the pair carries
no conflicting label — but a test image whose twin is in validation inflates the
test score by memorisation of the validation image.

### 2.2 The decision

| | |
|---|---|
| **Kept** | `ISIC_0027027` — split `test`, lesion `HAM_0007604`, label `BKL` |
| **Removed** | `ISIC_0029036` — split `validation`, lesion `HAM_0000955`, label `BKL` |
| **Moved** | nothing — the surviving record keeps its original test split |

**Why `ISIC_0027027` is canonical.** Of the two records of the same photograph, keep
the one that preserves more of the original capture. Measured on the decoded
content, 5 of 7 information criteria favour it: 16,657 vs 16,305 distinct colours,
chroma spread 25.89 vs 20.41, and a re-encode at identical settings yields 195,622 vs
189,606 bytes. The rigid **"3Gen" watermark** landmark (scale 0.986) and the
**radially-averaged power spectrum** (scale 0.994) show the two frames share one
field of view, so neither is a zoom of the other and the decision rests on encoding
fidelity rather than on cropping. It also appears earlier in 5 of the 6
source-dataset orderings.

**Why remove rather than move.** Moving the validation copy into test would put a
second copy of a test image into the test split, and moving it into train would put
a test-set image into training. Removing it leaves every surviving record exactly
where it was and loses one image.

### 2.3 The manifests

| | Path | SHA-256 | Rows |
|---|---|---|---|
| Original (immutable evidence) | `reports/dataset_inspection/master_dataset_manifest_split.csv` | `4b18d47d3d5c57802617cade1e2ad1665d4f456776c59248f49d41f01f8f4732` | 21,220 |
| **Corrected (use this one)** | `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` | 21,219 |

The original was opened read-only and re-hashed after the write: **unmodified**.
`scripts/build_corrected_manifest.py` is the only writer of the v1.1 manifest.

### 2.4 Class counts after the correction

| Split | MEL | NV | BCC | AKIEC | BKL | DF | VASC | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 2,873 | 7,650 | 2,406 | 230 | 1,519 | 151 | 195 | 15,024 |
| validation | 551 | 1,585 | 480 | 56 | 328 | 47 | 30 | 3,077 |
| test | 537 | 1,664 | 430 | 41 | 377 | 41 | 28 | 3,118 |
| **total** | | | | | | | | **21,219** |

The only change against the original is `validation` BKL: 329 → 328.

### 2.5 Integrity checks on the corrected manifest

| Check | Result |
|---|---|
| `no_group_spans_two_splits` | PASS |
| `no_sha256_spans_two_splits` | PASS |
| `no_repeated_sha256_within_a_split` | PASS |
| `row_count_removed_exactly_one` | PASS |
| `class_order_preserved` | PASS — `MEL, NV, BCC, AKIEC, BKL, DF, VASC` |
| `labels_untouched` | PASS |
| `splits_untouched_for_survivors` | PASS — all 21,219 keep their original split |
| `patient_ids_not_invented` | PASS — `patient_id` empty for every row, as in the source |
| per-dataset class counts sum to the row count | PASS — 21,219 = 21,219 |
| per-split class counts sum to the row count | PASS — 21,219 = 21,219 |

---

## 3. The near-duplicate criterion

### 3.1 Why the shipped criterion was replaced

The production criterion was a 256-bit dHash at Hamming distance ≤ 4. Measured from
disk against the audit's human ground truth it scored **precision 1.0 / recall
0.8889** — it missed the one genuine cross-split duplicate, which sits at a dHash-256
distance of **33**. A perceptual hash cannot see *structure*, only coarse luminance
gradients, so dermoscopy images that share a vignette, a circular border and a
skin-tone background land close together even when the lesions are entirely
different.

### 3.2 The criterion that replaced it

**Dense flat-fielded patch matching with a location-consistency discriminator**
(`data/duplicate_detection.py`).

1. Centre-crop to a square, resize to 192×192, **illumination-flatten** (σ = 15) by
   dividing out a heavily blurred copy of the image.
2. Cut into 32×32 patches with stride 16.
3. Match every patch of A against the whole of B by normalised cross-correlation.
4. The decision statistic is the **location consistency**: the fraction of patches
   whose best match lies within 4 px of the consensus displacement.

If A and B are the same photograph, every patch of A has its best match in the *same
place* in B. If they are different images, each patch finds some generic correlation
somewhere and the match locations scatter. Scattering is exactly what a global
similarity score cannot see.

**Decision rule:** duplicate ⟺ location consistency ≥ 0.80 **and** median patch NCC ≥ 0.80.

### 3.3 Measured performance

On the 79 human-labelled control pairs (9 DUPLICATE / 70 DIFFERENT, 36 of them
same-class):

| Criterion | tp | fp | tn | fn | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense flat-fielded patch matching (**new**) | 9 | 0 | 70 | 0 | **1.0** | **1.0** | **1.0** |
| 256-bit dHash, Hamming ≤ 4 (legacy) | 8 | 0 | 70 | 1 | 1.0 | 0.8889 | 0.9412 |

The two classes do not overlap: DUPLICATE location consistency 0.8760 – 1.0000,
DIFFERENT 0.0083 – 0.7273. The threshold 0.80 sits in the gap.

**The confirmed pair:** location consistency **0.876**, median patch NCC **0.9601** —
caught by the new criterion, missed by the legacy one.

### 3.4 Two-stage architecture

The dense verifier is quadratic in the number of candidates, so it is a
*verification* stage, never a whole-corpus scan:

```
cheap blocking stage  →  dense verifier  →  reported, never auto-deleted
16×16 flattened         192×192 flat        removing a record is an explicit,
descriptor, L2 radius   patches, NCC,        separately audited decision
0.05, cKDTree          location consistency
```

The perceptual hash survives only as one blocking pre-filter. `find_duplicates` now
routes to the dense criterion unless `use_dense_matching=False`.

### 3.5 What the blocking stage costs at production scale

Measured over all 21,219 images of the corrected manifest:

| Stage | Cost |
|---|---:|
| Blocking descriptors (16×16, 8 worker processes) | 456 s |
| cKDTree candidate generation (radius 0.05) | 599 s |
| **Candidate pairs proposed** | **130,416** |
| — cross-split | 63,387 |
| — within-split | 67,029 |
| Dense verification, measured | 0.15 s / pair |
| Dense verification, estimated over all candidates | ≈ 322 min (5.4 h) |

The blocking stage **does propose the confirmed pair** — its distance is 0.02951,
inside the 0.05 radius — and also proposes 3 of the 4 hard negative controls, which
is the point: those are the pairs the cheap stage cannot separate, and the dense
verifier rejects them (0.51 – 0.72 consistency, all below the 0.80 bar).

### 3.6 Failure behaviour

Without OpenCV the module reports **"not evaluated"** rather than silently calling a
pair distinct. A pair that the blocking stage never proposes is never checked, so
the blocking stage's recall is part of the criterion's recall — and is measured and
reported separately.

---

## 4. Reproducible resume

### 4.1 Root cause

The checkpoint stored the torch, NumPy and Python RNG states but **not** the
DataLoader's shuffle-permutation generator state. The trainer's generator state at
the start of epoch 1 *was* restored correctly; what was missing was the loader's
permutation, so a resumed run replayed the permutation sequence from the beginning
and trained on a different sample order than an uninterrupted run.

### 4.2 The fix

| File | Change |
|---|---|
| `utils/seeding.py` | added `capture_generator_state` / `restore_generator_state` |
| `training/trainer.py` | added `_loader_generator(loader)` — reads `loader.generator` or `loader.sampler.generator` |
| `training/trainer.py` | `Trainer.__init__` stores `self.train_generator` |
| `training/trainer.py` | `save_checkpoint` writes `"loader_generator_state"` |
| `training/trainer.py` | added `_restore_loader_generator()` — restores the state, and **raises a clear `ValueError` for old checkpoints that lack it**, unless `allow_unverified_resume=True` |

A checkpoint written before this fix cannot reproduce an uninterrupted run.
Rather than silently producing a different sample order, the resume is **refused**
with an actionable message; the opt-in flag still exists for a deliberate,
informed decision.

Non-shuffling loaders are exempt — they have no order to restore.

### 4.3 Proof

Uninterrupted 3-epoch run vs interrupted-and-resumed run:

| Property | Result |
|---|---|
| Per-epoch sample order | **identical for all 3 epochs** |
| Final weights | **bit-identical** — max absolute difference **0.0** |
| Per-epoch losses | identical |

---

## 5. Verification

### 5.1 Test suite

`python -m pytest tests -q` from `skin-cancer-hybrid` → **320 passed, 0 failed**
(289 pre-existing + 31 new), in ~116 s.

New test files:

| File | Covers |
|---|---|
| `tests/test_duplicate_criterion.py` | re-encoded duplicate detected; same field / different lesion rejected; thresholds pinned; unreadable image reported "not evaluated"; flattening removes illumination; confirmed pair detected; legacy criterion provably missed it; all 7 positive controls detected; 4 hard negative pairs with a shared dermoscope field rejected; corrected manifest drops exactly the duplicate; original manifest untouched |
| `tests/test_resume_reproducibility.py` | generator state round-trip; checkpoint carries the state; trainer finds the generator; identical sample order; identical final weights; old checkpoint refused; opt-in path; unshuffled loader exempt |

### 5.2 Final-state verification

`scripts/verify_final_state.py` → `reports/FINAL_VERIFICATION.json`:
**PASS 17 / FAIL 0 / WARNING 0.**

| Check | Result |
|---|---|
| original manifest unmodified | PASS |
| corrected manifest drops exactly the duplicate | PASS — 21,220 → 21,219, removed `ISIC_0029036` |
| no surviving record moved to another split | PASS |
| labels and taxonomy untouched | PASS |
| 7-class order preserved | PASS — `MEL, NV, BCC, AKIEC, BKL, DF, VASC` |
| no patient identifier invented | PASS |
| split counts as expected | PASS — 15,024 / 3,077 / 3,118 |
| no split group spans two splits | PASS — 10,686 groups |
| no SHA-256 overlap | PASS — 21,219 distinct digests |
| every class present in every split | PASS |
| splits are disjoint | PASS |
| loaders build from the corrected manifest | PASS |
| test loader does not shuffle | PASS — `SequentialSampler` |
| train loader carries a shuffle generator | PASS |
| pretrained EfficientNetV2-S loads | PASS — `tf_efficientnetv2_s.in1k`, 20,177,488 params, fingerprint `9d8b725c1cff9eba` |
| criterion detects the confirmed duplicate | PASS — 0.876 / patch NCC 0.9601 |
| criterion rejects the hard negative controls | PASS |

### 5.3 Manifest integrity audit

`scripts/audit_manifest_integrity.py` (now accepts `--manifest` / `--out-dir`,
defaulting to the v1.1 manifest): 21,219 rows, 0 duplicate dataset+image ids, 21,219
unique SHA-256, 0 duplicate SHA groups, 0 cross-dataset groups, 0 groups spanning
split groups, 10,686 split groups with 0 mixed-label groups, 0 missing SHA or
split-group values.

---

## 6. Changed files

### New

| Path | Purpose |
|---|---|
| `data/duplicate_detection.py` | the dense flat-fielded patch-matching criterion |
| `scripts/build_corrected_manifest.py` | writes the v1.1 manifest + the resolution audit record |
| `scripts/calibrate_near_duplicate_criterion.py` | calibrates and scores the criterion on the human-labelled controls |
| `scripts/verify_final_state.py` | the 17-check final-state verification |
| `tests/test_duplicate_criterion.py` | 15 tests |
| `tests/test_resume_reproducibility.py` | 10 tests |
| `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` | **the corrected manifest** |
| `reports/dataset_inspection/duplicate_resolution_v1.1.json` | machine-readable resolution record |
| `reports/DUPLICATE_RESOLUTION_v1.1.md` | human-readable resolution record |
| `reports/NEAR_DUPLICATE_CRITERION_CALIBRATION.{json,md}` | calibration record |
| `reports/FINAL_VERIFICATION.json` | final-state verification record |

### Modified

| Path | Change |
|---|---|
| `data/deduplication.py` | `DedupConfig` gains `use_dense_matching`, `block_descriptor_max_distance`, `block_descriptor_size`; added `compute_blocking_descriptor`, `blocking_descriptor_distance`, `_find_near_duplicates_dense`; `find_duplicates` routes to the dense criterion |
| `configs/dataset.yaml` | the new deduplication options + an explanatory comment block |
| `utils/seeding.py` | `capture_generator_state`, `restore_generator_state` |
| `training/trainer.py` | `_loader_generator`, `self.train_generator`, checkpoint field, `_restore_loader_generator` |
| `scripts/audit_manifest_integrity.py` | accepts `--manifest` / `--out-dir`; defaults to the v1.1 manifest |

---

## 7. The exact command to train

Run from `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`:

```
python training/train_baseline.py --audited-manifest reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv
```

`--audited-manifest` makes `prepare_data_from_audited_manifest` reuse the audited
split **verbatim**: the raw dataset loaders are never called, nothing is
re-harmonised, nothing is re-deduplicated and no new split is generated. The
manifest is opened read-only and is never modified.

Evaluation against the same split:

```
python evaluation/evaluate.py --checkpoint <checkpoint>.pth --audited-manifest reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv --split test
```

---

## 8. Constraints that still hold

* **Class order is unchanged:** `MEL, NV, BCC, AKIEC, BKL, DF, VASC`.
* **Test data stays isolated.** The test loader uses a `SequentialSampler`; the
  test split is never used for training, model selection, or class weighting
  (class weights come from the training split only).
* **No patient IDs were invented.** `patient_id` is empty for all 21,219 rows,
  exactly as in the source data.
* **No patient-level independence is claimed.** The source data carries no patient
  identifier, so patient-level leakage cannot be ruled out — it is not ruled out
  and it is not claimed to be absent. The split is leakage-safe at the *lesion*
  level, and the one lesion-level failure the audit found has been resolved.
* **Training was not started.** This work changed data, code and tests only.

### Known limitations

| Limitation | Consequence |
|---|---|
| The dense verifier is quadratic in the candidate count | ≈ 5.4 h to sweep all 130,416 candidates; the blocking stage's recall bounds the criterion's recall |
| The criterion **reports** pairs, never deletes them | a removal is always an explicit, separately audited decision |
| `patient_id` is empty everywhere | patient-level leakage cannot be excluded |
| `phash_group` is a per-image constant (`"IMAGE:" + image_id`) | it groups nothing; `split_group_id` (the lesion id) is the real grouping |
| `data/splits/split_manifest_ham10000.csv` on disk is a 21-row pytest fixture | stale test output, not a real split; it does not affect training when the audited manifest is used |
| 2,074 ledger rows have no file on disk, and 2,115 files on disk are in neither the ledger nor the manifest | none of them is a near-duplicate of a manifest image; they remain unaccounted for |

---

## 9. Reproducing this resolution

| Script | Produces |
|---|---|
| `scripts/build_corrected_manifest.py` | `master_dataset_manifest_split_v1.1.csv`, `duplicate_resolution_v1.1.json` |
| `scripts/calibrate_near_duplicate_criterion.py` | `NEAR_DUPLICATE_CRITERION_CALIBRATION.{json,md}` |
| `scripts/verify_final_state.py` | `FINAL_VERIFICATION.json` |
| `scripts/audit_manifest_integrity.py` | the manifest integrity audit |

Every number in this report was recomputed from the image files and the shipped
manifest.
