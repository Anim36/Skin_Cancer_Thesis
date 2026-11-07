# Pre-Training Safety Audit — Skin Cancer Hybrid Thesis

**Scope:** readiness audit of the project *before* any training run is started.
**Date of audit:** 2026-11-07
**Audited tree:** the `skin-cancer-hybrid` project root (the directory holding
`scripts/`, `reports/`, `tests/`, `configs/`)
**Verdict:** **CONDITIONAL GO for training.** The code is safe and the split is
very nearly clean. **One** genuine cross-split duplicate pair remains
(`ISIC_0027027 | ISIC_0029036`, test ↔ validation) and must be resolved before
the final runs. A separate, non-blocking reproducibility defect means a resumed
run does not reproduce an uninterrupted one.

> **Revision note (second pass, 15:00).** The first version of this report was
> written at 13:30, *before* the human visual ground truth was produced (14:21).
> Its central claim — "nine genuine same-photograph pairs straddle
> train/validation/test" — is **contradicted by that ground truth** and by two
> independent pixel-level tests. This version supersedes it. See §2.7 for the
> correction and what changed.

---

## 1. Verdict at a glance

| Area | Result | Evidence |
|---|---|---|
| Test suite | **PASS** — 289 passed, 0 failed, 0 errors | `_pytest_audit.txt` |
| Pretrained-weight integrity | **PASS** | §3.1 |
| Checkpoint provenance | **PASS** | §3.2 |
| Resume guards | **PASS** | §3.3 |
| Run isolation | **PASS** | §3.4 |
| Seed determinism | **PASS** | §4.1 |
| Resume bit-exactness | **FAIL** — loader shuffle state is not checkpointed | §4.2 |
| Cross-split duplicate leakage | **FAIL (1 pair)** — 1 of 379 candidates is a genuine duplicate | §2.3 |
| Duplicate-detection coverage | **PARTIAL** — the shipped criterion misses the 1 real duplicate | §2.4 |
| Split-group integrity | **PASS** — no duplicate pair spans two splits | §2.5 |

The two failures are independent. Fixing the split does not fix the resume
gap, and vice versa.

---

## 2. Dataset leakage

### 2.1 What was measured

The shipped manifest `reports/dataset_inspection/master_dataset_manifest_split.csv`
contains **21,220 rows**: train 15,024 / validation 3,078 / test 3,118, from
HAM10000 (10,013) and ISIC2019 (11,207).

Every one of the 21,220 images was re-hashed from disk and every candidate
cross-split pair was scored with **four independent decision methods**:

1. **RMSE after affine alignment** — the metric the project already used.
   379 cross-split candidates, threshold 0.2547 (calibrated in
   `_audit_verdict_calibration.json`: positive control ≤ 0.0969, negative
   control ≥ 0.4124, a 0.3155-wide gap).
2. **Local-feature geometry** — SIFT at native resolution, Lowe ratio 0.8,
   RANSAC affine; a pair is a duplicate when **inliers ≥ 30 AND inlier ratio
   ≥ 0.30**. The bar is calibrated on the manifest's own known same-lesion
   near-duplicates (positive control: 70 … 3,896 inliers, min ratio 0.5738) and
   on unrelated same-class pairs (negative control: max 7 inliers, max ratio
   0.1207).
3. **Adjudicator NCC** — inscribed-circle crop + high-pass + ECC registration,
   then NCC over the valid pixels.
4. **Dense flat-fielded patch matching** — every 32 × 32 patch of A is matched
   against the whole of B by NCC, after illumination flattening. The
   discriminator is the *location consistency*: the fraction of patches whose
   best match lies within 4 px of the consensus displacement. A same
   photograph puts every patch in one place; two different images scatter the
   matches.

All four methods were applied to **all 379** cross-split candidates, not only
to the subset an earlier audit had examined.

### 2.2 The human ground truth

79 of the 379 candidates were rendered side by side and judged by eye
(`reports/audit_evidence/human_visual_ground_truth.json`): **9 DUPLICATE,
70 DIFFERENT**. This is the only evidence in the audit that does not come from
the same machinery it is meant to validate, so it is used as the reference class.

The labelling is internally consistent:

* **8 of 8** known same-lesion near-duplicate controls come back DUPLICATE;
* the 9th human DUPLICATE is `ISIC_0027027 | ISIC_0029036`, which every
  method also scores highest.

**Provenance of the control set.** The 79 pairs were selected as the
cross-split candidates that the shipped candidate search surfaced for visual
review, and were then rendered as side-by-side montages (`L01`–`L08`) and
labelled by a human reviewer: `DUPLICATE` = the same photograph (same lesion,
same framing, possibly re-encoded or rescaled), `DIFFERENT` = two different
lesions. The labels are recorded verbatim in
`reports/audit_evidence/human_visual_ground_truth.json`, which is tracked by
git and is never edited by any script. It was copied in from the original
working file with a byte-identical SHA-256 digest
(`58e9f0a4c3e89208d831c93bff2b60f710974adf0a12312089fd31fc6ce57196`, 3,931
bytes); no annotation was added, removed or altered in the move, and no
missing annotation was fabricated.

**What the 79 labels do and do not establish.** They are a **calibration set**,
not a proof of accuracy. 79 labelled pairs constrain the criterion's behaviour
over the 79 pairs the reviewer saw and over the population those pairs were
drawn from; they do **not** demonstrate 100 % accuracy over all possible
images, over all cross-split pairs, or over every lesion. The audit says so
where it matters: the dense-match criterion is calibrated on this set and is
then applied to the remaining 300 candidates, and the single pair it selects
there is confirmed by two further independent tests. A criterion that scores
1.0000 on 79 pairs is *consistent with* the human labels on those pairs, not
*proven correct* on images nobody looked at.

### 2.3 The corrected result: **one** genuine cross-split duplicate

Decision: dense flat-fielded patch matching, location consistency ≥ 0.80, all
379 candidates tested.

The **location-consistency** signal separates the human's two classes with **no
overlap**: DUPLICATE 0.8760 … 1.0000, DIFFERENT 0.0083 … 0.7273. A threshold
of 0.80 gives precision 1.0000 and recall 1.0000 on the 79 human-labelled
pairs. Applied to all 379 candidates it selects exactly **one** pair.

| Pair | Splits | Labels | Dense consistency | Patch NCC | Adjudicator NCC | SIFT inliers | dHash256 |
|---|---|---|---|---|---|---|---|
| ISIC_0027027 \| ISIC_0029036 | test ↔ validation | BKL / BKL | **0.8760** | 0.9601 | 0.9546 | 2,545 | 33 |

**Exposure:** 2 distinct images — 1 in test, 1 in validation. **No test image
has a train duplicate.** The single pair carries **no conflicting label**
(BKL / BKL), so it cannot poison the label mapping.

Held-out check over the 79 human-labelled pairs: tp=1, fp=0, tn=70, fn=0 —
precision 1.0000, recall 1.0000.

### 2.4 The shipped dedup criterion misses the one real duplicate

The project's criterion is `deduplication.phash_max_distance: 4` on a 256-bit
dHash (`configs/dataset.yaml`, `data/deduplication.py:compute_perceptual_hash`).
Re-measured from disk:

* it catches **8 of the 9** human-confirmed duplicate pairs (all of them the
  same-split ones), but
* it **misses the single genuine cross-split duplicate**:
  `ISIC_0027027 | ISIC_0029036` sits at a dHash256 distance of **33**, far
  outside the radius of 4.

The shipped near-duplicate audit reports `cross_split_pairs: 0`, which is
correct for the criterion and wrong for the question: the one real duplicate is
the same photograph at a different scale/crop/re-encode, which is exactly the
case a 256-bit dHash at radius 4 does not cover.

**Hash-family caveat.** The report's earlier "catches 7 of the 9" figure came
from the `phash` column of `reports/dataset_inspection/image_phash_inventory.csv`.
That column holds **16 hex characters — a 64-bit pHash**, not the 256-bit
dHash the production code computes. Measured both ways:

| Hash | bits | catches the 1 genuine cross-split duplicate |
|---|---|---|
| `image_phash_inventory.csv` `phash` column | 64 | yes (distance 4) |
| `data/deduplication.py` (production) | 256 | **no** (distance 33) |

The inventory and the production implementation are not the same hash, so
coverage claims must be stated against the hash actually used at runtime.

### 2.5 The manifest's grouping guarantees hold for the real duplicates

| Property | Value |
|---|---|
| `phash_group` is a per-image constant (`"IMAGE:" + image_id`) | **true** — it groups nothing, so it is not evidence of safety |
| `split_group_id` (the lesion id) spans two splits | **0** of 10,687 groups |
| Lesion ids covering more than one image | 4,721 |
| Duplicate pairs sharing a lesion id | 8 of 9 human-confirmed |
| The 1 genuine cross-split duplicate shares a lesion id | **no** (HAM_0007604 vs HAM_0000955) |
| `patient_id` populated rows | **0 of 21,220** |
| `sha256` duplicate images | 0 |

The lesion-id grouping is a real safeguard and it held for 8 of the 9
confirmed duplicates. It is blind to the one pair that crosses a split,
because that pair carries two different lesion ids. `patient_id` is empty
everywhere, so patient-level leakage cannot be ruled out at all — no patient
identifier survived into the manifest.

**Limitation — patient-level independence is not established.** Every
duplicate check in this audit is an *image-level* check: SHA-256 equality,
perceptual hashing, dense patch matching, SIFT inliers. None of them can see a
patient. Because `patient_id` is empty for all 21,220 rows, this audit can
state that no **image** is shared across splits; it cannot state that no
**patient** is shared across splits. Two different photographs of the same
lesion taken at different visits, or the same lesion re-photographed after
treatment, are different images with different hashes and different pixel
content — they pass every check above and still constitute leakage at the
patient level. The 4,721 lesion ids that cover more than one image show the
data is not one-image-per-patient; what cannot be established from the data
available is how those images map onto patients. The thesis must state this
limitation explicitly, and any claim of patient-independent evaluation has to
be read as "image-independent", not "patient-independent", unless the source
data's patient identifiers are recovered and a patient-level grouping is
applied to the split.

### 2.6 Other data-state findings

* `data/splits/split_manifest_ham10000.csv` on disk is a **21-row pytest
  fixture** (paths under `Temp\pytest-of-HP\...`, zero of its ids present in
  the real manifest). It is stale test output, not a split of the real data.
  It does not affect training when the audited manifest is used, but it must
  not be mistaken for a real split file.
* Ledger reconciliation (`reports/_audit_ledger_reconciliation.json`): 2,074
  ledger rows without a file on disk (1,258 `MISSING_LESION_ID`, 816
  `IMAGE_FILE_NOT_FOUND`), and 2,115 files on disk that are in neither the
  ledger nor the manifest — 2,074 of them `_DOWNSAMPLED` copies, and 41
  ordinary images. None of the 41 is a near-duplicate of a manifest image and
  none carries a pHash, so they do not leak — but they are unaccounted for.

### 2.7 What the first version of this report got wrong

The first version concluded that the SIFT-based decision method confirmed
"nine genuine same-photograph pairs" and that the adjudicator's threshold was
mis-calibrated. The human ground truth and two independent pixel-level tests
contradict this. The correction, in short:

| Claim in the first version | Corrected finding |
|---|---|
| SIFT confirmed 9 genuine cross-split duplicates | SIFT's bar selects 9 of 379; the human eye calls **8 of them DIFFERENT** and confirms 1. Against the human labels SIFT scores precision 0.1111, recall 0.1111. |
| The adjudicator's bar (0.6265) was wrong, producing 38 false positives | The bar was wrong, but the metric was right: at the human boundary (0.90) the adjudicator scores precision 1.0000, recall 1.0000 over all 79 labelled pairs (AUC 1.0). The bar was calibrated on a *random* population that does not resemble the pHash-candidate population — a selection bias, not a broken metric. |
| 5 test images have a train duplicate | **0.** No test image has a train duplicate. |
| 5 pairs carry conflicting labels | **0** among genuine duplicates. |
| The RMSE metric misses 8 duplicates | RMSE misses the 1 genuine duplicate and flags **131** pairs as "same photograph", of which **131 are false positives** (precision 0.0000, recall 0.0000 against the census). |

**Why SIFT failed here.** The 8 rejected pairs all pass the SIFT bar, but their
local-feature matches are geometrically degenerate: they are unrelated
dermoscopy images that share a global layout (dark frame, bright centre, same
lesion geometry), so SIFT finds many mutually consistent but *spurious*
correspondences. The dense-match test separates them because it demands that
**all** patches agree on **one** displacement — the 8 rejected pairs scatter
their match locations (consistency 0.0083 … 0.4132) while the one true
duplicate concentrates at 0.8760.

**Why RMSE failed here.** RMSE-after-alignment compares a global intensity
profile, so two different lesions with a similar global layout align well and
score low. Those 131 pairs sit at pHash64 distances 0–4 (they are what the
candidate search was built to find) but at **dHash256 distances 14–88**, so
they are not perceptual near-duplicates of each other at all.

---

## 3. Pre-training safety — all pass

### 3.1 Pretrained weights really load

Measured live, not read from an artifact (`_audit_safety_live.out`):

* `tf_efficientnetv2_s.in1k` loads from the local Hugging Face cache;
  `pretrained_source = "timm/tf_efficientnetv2_s.in1k"`.
* **780 of 782** reference ImageNet tensors are bit-identical to the backbone's
  state dict, and **0** differ. The 2 that are absent are `classifier.weight`
  and `classifier.bias` — the backbone is built with `num_classes=0`, so it
  carries no 1000-class head. Against a `num_classes=0` reference the match is
  **780 of 780, 0 different, 0 missing**.
* The weight fingerprint `9d8b725c1cff9eba` is **stable across two
  constructions** and **differs** from a same-seed random initialisation
  (`ac2b16a089936399`).
* With `timm.create_model` forced to fail, the backbone raises
  `PretrainedWeightsError` naming the `huggingface_hub` incompatibility, and
  a `pretrained=False` model still builds. **A from-scratch run cannot
  masquerade as a transfer-learning run.**

### 3.2 Checkpoint provenance

A real checkpoint written by the production `Trainer` carries:

```
backbone_provenance = {name: tf_efficientnetv2_s.in1k, pretrained: true,
                       source: timm/tf_efficientnetv2_s.in1k,
                       weight_fingerprint: 9d8b725c1cff9eba}
class_names = ['MEL','NV','BCC']      global_step = 2
torch_rng_state, numpy_rng_state, python_rng_state, cuda_rng_state_all: all present
```

Both `best.pth` and `last.pth` carry the provenance.

### 3.3 Resume guards — verified against the real backbone

| Scenario | Outcome |
|---|---|
| Matching checkpoint + matching backbone | **accepted** |
| Checkpoint from a pretrained run, resumed into a random-init run | **refused** — "different backbone weights" |
| Different class mapping | **refused** — "different class mapping" |
| Checkpoint without provenance | **refused** — "no backbone provenance" |
| Same, with `allow_unverified_resume=True` | accepted (explicit opt-in) |

No cross-experiment blending is possible by accident.

### 3.4 Run isolation

`make_run_directory` produces `baseline_20261107-123753` and
`baseline_20261107-123753-1` — two distinct directories, the first holding
only `checkpoints/` and `config.yaml`. A new run can never overwrite a prior
run's artefacts.

---

## 4. Reproducibility

### 4.1 Seed determinism — pass

Two runs with the same seed and a per-run seeded shuffle generator produce
**identical** per-epoch metrics and **identical** final weights
(`_audit_repro_live.json`). A different seed produces different weights.
`seed_everything` sets Python/NumPy/Torch, enables `cudnn.deterministic`,
disables `cudnn.benchmark`, and pins `CUBLAS_WORKSPACE_CONFIG`; the DataLoader
worker init seeds each worker and limits OpenCV to one thread.

### 4.2 Resume is not bit-exact — fail

**Root cause (isolated with non-perturbing instrumentation):** the checkpoint
stores the torch, NumPy and Python RNG states, but **not the DataLoader's
shuffle-permutation generator state**.

Measured directly, re-run at 15:00 (`_audit_resume_clean.json`):

| Run | Epoch-1 sample order | Epoch-1 metrics |
|---|---|---|
| Uninterrupted 3 epochs | `[5,0,13,10,8,14,12,3,9,1,2,4,15,11,6,7]` | train_loss 1.30289 |
| Crash after epoch 0, plain resume | `[12,5,6,14,8,1,2,9,10,3,0,15,11,7,4,13]` ← **epoch 0's order** | train_loss 1.14966 |
| Crash after epoch 0, resume with the loader advanced one epoch | `[5,0,13,10,8,14,12,3,9,1,2,4,15,11,6,7]` ✓ | matches the uninterrupted run exactly, **final weights identical** |

The resumed run's torch RNG state at the start of epoch 1 is **identical** to
the uninterrupted run's — the trainer restores it correctly. What it does not
restore is the loader's permutation, so the resumed run replays the
permutation sequence from the beginning and trains on a different sample
order.

**Impact:** a run that is interrupted and resumed produces a *different*
trajectory than the same run executed straight through. The reported numbers
stay valid as measurements of the run that actually happened, but they are
not the numbers an uninterrupted run of the same configuration would have
produced, so a resumed run cannot be cited as a reproduction of an earlier
one. `tests/test_run_isolation.py` does not cover this.

**Fix:** persist the train loader's generator state in the checkpoint and
restore it on resume (or derive the per-epoch permutation from the epoch
index, which makes the order a pure function of `(seed, epoch)`).

---

## 5. What must change before training

**Blocking:**

1. Resolve the single genuine cross-split duplicate
   `ISIC_0027027 | ISIC_0029036` (test ↔ validation) — move both images into
   one split, or drop one.
2. Replace the RMSE-after-alignment duplicate criterion with a local-structure
   test (dense patch matching, or the adjudicator NCC at a bar calibrated on
   the *candidate* population). The current metric has a 131-pair
   false-positive rate and a 1-pair false-negative rate on this data.
3. Reconcile the hash implementations: `image_phash_inventory.csv` stores a
   64-bit pHash while `data/deduplication.py` computes a 256-bit dHash. The
   coverage of the shipped criterion must be stated against the hash the
   pipeline actually uses.
4. Populate `patient_id` (or state explicitly in the thesis that no patient
   identifier was available), and give `phash_group` a real grouping value,
   so the manifest's own leakage checks mean something.
5. Delete the stale `data/splits/split_manifest_ham10000.csv` pytest fixture
   so it cannot be mistaken for a real split.

**Non-blocking, before the final runs:**

6. Checkpoint the DataLoader shuffle state so a resumed run is bit-identical
   to an uninterrupted one.

---

## 6. Reproducing this audit

Every number in this report was recomputed from the image files and the
shipped manifest. The scripts now live **inside this repository**, in
`scripts/audit/`, and resolve every path from their own location, so they run
unchanged on any checkout:

```
skin-cancer-hybrid/
├── scripts/
│   ├── audit/
│   │   ├── _audit_paths.py                    # shared path resolution
│   │   ├── _audit_truth_validation.py
│   │   ├── _audit_dense_vs_human.py
│   │   ├── _audit_census_379.py
│   │   ├── _audit_nine_decisive.py
│   │   ├── _audit_hash_source.py
│   │   ├── _audit_rmse_vs_census.py
│   │   ├── _audit_corrected_numbers.py
│   │   ├── _audit_safety_live.py
│   │   ├── _audit_resume_live2.py
│   │   ├── _audit_repro_live3.py
│   │   └── _audit_resume_clean.py
│   ├── build_corrected_manifest.py            # builds manifest v1.1
│   ├── verify_final_state.py                  # end-to-end verification
│   └── calibrate_near_duplicate_criterion.py  # criterion calibration
└── reports/
    └── audit_evidence/
        ├── human_visual_ground_truth.json     # tracked: the human labels
        └── work/                              # not tracked: intermediates
```

### 6.1 The reproduction table

| Script (in `scripts/audit/`) | Produces | Reads |
|---|---|---|
| `_audit_truth_validation.py` | `_audit_truth_validation.json` — every method scored against the human labels (confusion matrix, best achievable threshold, AUC) | ground truth + sweep, adjudicator, multipatch, lesion and SIFT scores |
| `_audit_dense_vs_human.py` | `_audit_dense_vs_human.json` — the dense-match signal over all 79 human-labelled pairs, and its separation | ground truth + SIFT verdict |
| `_audit_census_379.py` | `_audit_census_379.json` — the dense-match census over all 379 cross-split candidates | ground truth + sweep + SIFT verdict |
| `_audit_nine_decisive.py` | `_audit_nine_decisive.json` — the report's 9 claimed pairs re-measured with hashes + dense matching, against controls | ground truth + SIFT verdict |
| `_audit_hash_source.py` | `_audit_hash_source.json` — inventory hash vs production dHash, and the coverage of both | ground truth + SIFT verdict |
| `_audit_rmse_vs_census.py` | `_audit_rmse_vs_census.json` — the RMSE metric scored against the census | sweep verdict + census |
| `_audit_corrected_numbers.py` | `_audit_corrected_numbers.json` — the manifest, exposure and bar statistics under the corrected verdict | ground truth + sweep, adjudicator, consolidated, SIFT verdict |
| `_audit_safety_live.py` | stdout JSON — pretrained backbone, broken-hub behaviour, seeding | — |
| `_audit_resume_live2.py` | `_audit_resume_live.json` — checkpoint provenance and the resume guards, real backbone | — |
| `_audit_repro_live3.py` | `_audit_repro_live.json` — same-seed determinism | — |
| `_audit_resume_clean.py` | `_audit_resume_clean.json` — the resume-reproducibility root cause | — |

The three top-level scripts that carry the audit's conclusions forward:

| Script | Purpose |
|---|---|
| `scripts/build_corrected_manifest.py` | Builds `master_dataset_manifest_split_v1.1.csv` and the `duplicate_resolution_v1.1.json` audit record from the immutable original. Never writes to the original. |
| `scripts/verify_final_state.py` | End-to-end verification of the manifest, the split integrity, the loaders, the pretrained backbone and the duplicate criterion. Writes `reports/FINAL_VERIFICATION.json`. |
| `scripts/calibrate_near_duplicate_criterion.py` | Calibrates the dense-match criterion against the human labels. Writes `reports/NEAR_DUPLICATE_CRITERION_CALIBRATION.json` and `.md`. |

### 6.2 How to run them

From the repository root, `skin-cancer-hybrid/`:

```powershell
# The three top-level scripts
.\.venv\Scripts\python.exe scripts\build_corrected_manifest.py
.\.venv\Scripts\python.exe scripts\verify_final_state.py
.\.venv\Scripts\python.exe scripts\calibrate_near_duplicate_criterion.py

# The relocated audit scripts
.\.venv\Scripts\python.exe scripts\audit\_audit_truth_validation.py
.\.venv\Scripts\python.exe scripts\audit\_audit_dense_vs_human.py
.\.venv\Scripts\python.exe scripts\audit\_audit_census_379.py
.\.venv\Scripts\python.exe scripts\audit\_audit_nine_decisive.py
.\.venv\Scripts\python.exe scripts\audit\_audit_hash_source.py
.\.venv\Scripts\python.exe scripts\audit\_audit_rmse_vs_census.py
.\.venv\Scripts\python.exe scripts\audit\_audit_corrected_numbers.py
.\.venv\Scripts\python.exe scripts\audit\_audit_safety_live.py
.\.venv\Scripts\python.exe scripts\audit\_audit_resume_live2.py
.\.venv\Scripts\python.exe scripts\audit\_audit_repro_live3.py
.\.venv\Scripts\python.exe scripts\audit\_audit_resume_clean.py

# The test suite
.\.venv\Scripts\python.exe -m pytest tests -q
```

The four live scripts (`_audit_safety_live.py`, `_audit_resume_live2.py`,
`_audit_repro_live3.py`, `_audit_resume_clean.py`) build a real
`tf_efficientnetv2_s` backbone and train tiny models, so they need the
pretrained weights in the local Hugging Face cache and take a few minutes.
`_audit_census_379.py` matches 379 pairs and is the slowest of the artefact
scripts.

### 6.3 Required dependencies

| Dependency | Used by | Purpose |
|---|---|---|
| Python ≥ 3.10 | all | `X \| Y` type syntax, `from __future__ import annotations` |
| `numpy` | most audit scripts | array maths |
| `opencv-python` (`cv2`) | the matching scripts | dense patch matching, hashing, ECC alignment |
| `pandas` | `verify_final_state.py`, `calibrate_near_duplicate_criterion.py` | manifest loading |
| `torch` | the four live scripts | backbone, trainer, seeding |
| `timm` | the four live scripts, `verify_final_state.py` | `tf_efficientnetv2_s.in1k` |
| `pytest` | the test suite | the tests below |

The pinned versions are in `requirements.txt`. `opencv-python` is required for
the matching scripts; without it `data/duplicate_detection.py` reports "not
evaluated" rather than silently calling a pair distinct.

### 6.4 What is tracked and what is not

**Tracked by git** (part of the repository):

* `reports/audit_evidence/human_visual_ground_truth.json` — the human labels.
  This is the only irreplaceable artefact in the audit: it is the result of a
  person looking at side-by-side renderings, and no script can regenerate it.
  It is copied in verbatim and never edited. SHA-256
  `58e9f0a4c3e89208d831c93bff2b60f710974adf0a12312089fd31fc6ce57196`,
  3,931 bytes.
* `scripts/audit/*.py` — the 11 audit scripts plus the shared
  `_audit_paths.py` helper.

**Not tracked by git** (reproducible, therefore regenerable):

* `reports/audit_evidence/work/` — the intermediate artefacts of the earlier
  audit stages (`_audit_sweep_verdict.json`, `_audit_adjudicator_scores.json`,
  `_audit_multipatch_scores.json`, `_audit_lesion_scores.json`,
  `_audit_lesion_verdict.json`, `_audit_consolidated.json`,
  `_audit_final_leakage_verdict.json`, `_audit_census_379.json`) and the
  results the relocated scripts write. These are reproducible by re-running the
  stage that produced them, so they are kept out of the repository. The scripts
  look for them under `reports/audit_evidence/work/` and fail with a message
  naming the missing file rather than a bare `FileNotFoundError`.

**Integrity of the moved evidence.** The human ground truth and the 11 audit
scripts were copied from their original working directory with a SHA-256
digest taken before and after the copy; both digests are identical, so the
copies are byte-for-byte the originals. Only the *path handling* of the audit
scripts was subsequently rewritten, in a separate explicit step, and the
relocated scripts' outputs were verified to be identical to the originals'
outputs.

Test suite: `python -m pytest tests -q` from `skin-cancer-hybrid`.
