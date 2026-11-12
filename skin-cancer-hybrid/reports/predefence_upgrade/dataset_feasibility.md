# Dataset Feasibility Audit — Pre-Defence Upgrade

**Scope:** read-only audit of the data available to the audited manifest.
**Method:** direct inspection of the manifest CSVs and the raw dataset
metadata files. No data file was modified, re-generated, re-split or re-run.
No `--force` was used on any pipeline.

---

## 1. Audited manifest integrity

| File | Bytes | Rows | SHA-256 |
|---|---|---|---|
| `master_dataset_manifest_split.csv` (V3) | 5,100,810 | 21,220 | `4b18d47d3d5c57802617cade1e2ad1665d4f456776c59248f49d41f01f8f4732` |
| `master_dataset_manifest_split_v1.1.csv` | 5,079,349 | 21,219 | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` |

**The v1.1 manifest matches the expected digest exactly**
(`7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2`). It
differs from the V3 manifest by exactly one row: `ISIC_0029036` was removed.
Both digests are pinned in `.gitattributes` with `-text` so a clone reproduces
them byte for byte.

Columns (13):

```
image_path, dataset, image_id, lesion_id, patient_id, native_label,
canonical_label, phash_group, split_group_id, split_eligible, label_status,
sha256, split
```

**There is no `metadata` column.** This is the single most consequential
finding for the architecture upgrade.

---

## 2. Dataset composition

The audited manifest contains **only two datasets**:

| Dataset | Rows | Share |
|---|---|---|
| HAM10000 | 10,012 | 47.2 % |
| ISIC2019 | 11,207 | 52.8 % |
| ISIC2018 | **0** | — |
| PAD-UFES-20 | **0** | — |

All 21,219 rows have `label_status = VALIDATED_7_CLASS`, `split_eligible = True`,
and a `canonical_label` in the 7-class taxonomy.

**Raw data on disk** (28.14 GiB total):

| Directory | Files | Size |
|---|---|---|
| `data/raw/ham10000/` | 10,016 | 2.58 GiB |
| `data/raw/isic2018/` | 15,213 | 13.07 GiB |
| `data/raw/isic2019/` | 25,335 | 9.13 GiB |
| `data/raw/pad_ufes20/` | 2,299 | 3.36 GiB |

10,015 HAM10000 images exist on disk and 10,012 are in the manifest (3 dropped
as duplicates). 25,331 ISIC2019 images exist on disk and 11,207 are in the
manifest — 14,124 ISIC2019 images are **not** in the audited split. The
manifest therefore represents a filtered subset of the raw pool, which is
consistent with the deduplication and eligibility rules that produced it.

---

## 3. Class distribution

### 3.1 Overall and per split

| Class | Train | Validation | Test | Total | Share |
|---|---|---|---|---|---|
| NV | 7,650 | 1,585 | 1,664 | 10,899 | 51.4 % |
| MEL | 2,873 | 551 | 537 | 3,961 | 18.7 % |
| BCC | 2,406 | 480 | 430 | 3,316 | 15.6 % |
| BKL | 1,519 | 328 | 377 | 2,224 | 10.5 % |
| AKIEC | 230 | 56 | 41 | 327 | 1.5 % |
| DF | 151 | 47 | 41 | 239 | 1.1 % |
| VASC | 195 | 30 | 28 | 253 | 1.2 % |
| **Total** | **15,024** | **3,077** | **3,118** | **21,219** | |

Class order is exactly `MEL, NV, BCC, AKIEC, BKL, DF, VASC`.

### 3.2 Class distribution per dataset

| Class | HAM10000 | ISIC2019 |
|---|---|---|
| MEL | 1,113 | 2,848 |
| NV | 6,703 | 4,196 |
| BCC | 514 | 2,802 |
| BKL | 1,098 | 1,126 |
| AKIEC | 327 | **0** |
| DF | 115 | 124 |
| VASC | 142 | 111 |

Imbalance is severe: NV is 51.4 % of the data, VASC 1.2 %. The ratio
NV:VASC is 43:1. This is why the weighted focal loss exists, and it is why
macro-F1 (not accuracy) is the correct model-selection metric — already the
case in `configs/training.yaml` (`monitor: val_macro_f1`).

### 3.3 Taxonomy verification — ISIC2019 AKIEC

The raw ISIC2019 ground truth is a **one-hot** file
(`ISIC_2019_Training_GroundTruth.csv`, columns `image, MEL, NV, BCC, AK, BKL,
DF, VASC, SCC, UNK`). Decoding it gives the native distribution:

| Native | Count |
|---|---|
| NV | 12,875 |
| MEL | 4,522 |
| BCC | 3,323 |
| BKL | 2,624 |
| **AK (AKIEC)** | **867** |
| SCC | 628 |
| VASC | 253 |
| DF | 239 |

ISIC2019's official codebook is `0=MEL 1=NV 2=BCC 3=AK(AKIEC) 4=BKL 5=DF
6=VASC 7=SCC`, so `AK` = AKIEC.

**Verified:** the audited manifest contains **0 rows** with `native_label == "AK"`
and **0 rows** with `dataset == ISIC2019` and `canonical_label == "AKIEC"`.
Every ISIC2019 row's `native_label` matches the decoded one-hot exactly
(0 mismatches across 11,207 rows). Every row is `label_status =
VALIDATED_7_CLASS`.

> **Why the 867 ISIC2019 AK images are absent.** ISIC2019's AK class is
> histopathologically "actinic keratosis / intraepithelial carcinoma", i.e. the
> intraepithelial (AKIEC) counterpart of SCC. The project's harmonisation
> excludes it from the 7-class head rather than merging it into AKIEC, because
> the AK/SCC boundary is a histopathological distinction that dermoscopic
> images alone cannot resolve, and the project's rule 3 forbids mapping AK or
> SCC to AKIEC without validated taxonomy justification. The 867 AK images are
> excluded (not relabelled); the 628 SCC images are likewise excluded.
>
> **A subtlety that must not be mis-stated.** 130 of the 867 AK image ids
> *do* appear in the manifest — but as **HAM10000 rows** labelled `AKIEC`.
> HAM10000 and ISIC2019 share the `ISIC_*` image-id namespace. Those 130 HAM10000
> AKIEC images are genuine HAM10000 AKIEC samples that happen to share an id
> with an ISIC2019 AK image; they are not ISIC2019 AK samples that were
> relabelled. Any statement of the form "ISIC2019 AKIEC = 0" must be phrased
> carefully to distinguish id collision from dataset membership.

---

## 4. Split integrity

### 4.1 Verified properties

| Check | Result |
|---|---|
| Duplicate `image_id` | **0** |
| Duplicate `sha256` groups | **0** |
| SHA-256 spanning two splits | **0** |
| `split_group_id` groups spanning splits | **0** (of 10,686 groups) |
| HAM10000 lesions spanning splits | **0** (7,469 distinct lesions) |
| ISIC2019 lesions spanning splits | **0** (3,218 distinct lesions) |
| `patient_id` populated | **0 / 21,219** (empty in every row) |
| `phash_group` populated | 21,219 / 21,219, all 21,219 distinct |

`split_group_id` values look like `HAM10000:LESION:HAM_0000550` — a real
lesion-level group, not a per-image one. The cross-check against the raw
HAM10000 `lesion_id` column confirms that every multi-image lesion stays inside
one split (0 spanning splits), and the same holds for ISIC2019's `lesion_id`.

**Consequence for the audit rule 5/6:** no patient identifier exists in the
data, and none is invented. `lesion_id` is a *lesion* identifier — HAM10000
groups 10,015 images into 7,470 lesions, and 1,956 lesions carry more than one
image. **HAM10000 `lesion_id` must never be described as a patient ID.**

### 4.2 `phash_group` semantics

`phash_group` is populated with a per-image value of the form
`IMAGE:ISIC_0024306` — 21,219 distinct values for 21,219 rows. It therefore
carries **no grouping information** in this manifest. It is a placeholder, not
a perceptual-hash cluster. The real grouping is `split_group_id`. This should
be stated explicitly in the thesis rather than presented as a grouping column.

---

## 5. Clinical metadata coverage

The metadata files exist for the datasets that are actually in the manifest.

### 5.1 HAM10000 — `data/raw/ham10000/HAM10000_images/HAM10000_metadata`

Header: `lesion_id, image_id, dx, dx_type, age, sex, localization, dataset`
— 10,015 rows.

| Field | Present | Missing |
|---|---|---|
| `age` | 9,955 (99.4 %) | 57 (0.6 %) |
| `sex` | 10,012 (100.0 %) | 0 |
| `localization` | 10,012 (100.0 %) | 0 |
| **all three** | **9,955 (99.4 %)** | 57 |

`localization` has 15 values (abdomen, acral, back, chest, ear, face, foot,
genital, hand, lower extremity, neck, scalp, trunk, upper extremity, unknown).
`sex` is female 4,552 / male 5,406 / unknown 57. `age` spans 0–85.

### 5.2 ISIC2019 — `data/raw/isic2019/ISIC_2019_Training_Metadata.csv`

Header: `image, age_approx, anatom_site_general, lesion_id, sex` — 25,331 rows.

| Field | Present | Missing |
|---|---|---|
| `age_approx` | 11,141 (99.4 %) | 66 (0.6 %) |
| `sex` | 11,141 (99.4 %) | 66 (0.6 %) |
| `anatom_site_general` | 11,068 (98.8 %) | 139 (1.2 %) |
| **all three** | **11,011 (98.3 %)** | 196 |

`lesion_id` is present for 11,207 / 11,207 manifest rows (3,218 distinct
lesions), all within a single split.

### 5.3 ISIC2019 field-name mapping

The ISIC2019 metadata uses different names from the project's schema:

| Project field (`MetadataConfig`) | HAM10000 | ISIC2019 |
|---|---|---|
| `age` (numerical) | `age` | `age_approx` |
| `sex` (categorical) | `sex` | `sex` |
| `localization` (categorical) | `localization` | `anatom_site_general` |

### 5.4 Coverage is stable across splits

| Dataset | Split | n | All three present |
|---|---|---|---|
| HAM10000 | train | 7,027 | 6,986 (99.4 %) |
| HAM10000 | validation | 1,478 | 1,467 (99.3 %) |
| HAM10000 | test | 1,507 | 1,502 (99.7 %) |
| ISIC2019 | train | 7,997 | 7,868 (98.4 %) |
| ISIC2019 | validation | 1,599 | 1,562 (97.7 %) |
| ISIC2019 | test | 1,611 | 1,581 (98.1 %) |

Availability is uniform across splits (97.7–99.7 %), so metadata presence is
**not** a confounder for the split comparison: a metadata-aware model is not
being handed a systematically different population in the test split.

### 5.5 PAD-UFES-20

`data/raw/pad_ufes20/metadata.csv` has 2,298 rows with a rich clinical schema
(`age`, `gender`, `region`, `skin_cancer_history`, `fitspatrick`, …). **It is
not in the audited manifest**, and the project rule 7 keeps it excluded from
primary training until taxonomy harmonisation is explicitly validated. Its
`gender` column (not `sex`) and `region` (not `localization`) would also need
renaming to enter the shared schema.

---

## 6. Segmentation mask availability

| Location | Files | In the audited manifest? |
|---|---|---|
| `data/raw/isic2018/ISIC2018_Training_GroundTruth/` | 2,594 PNG masks | **1** (id collision only) |
| `data/raw/isic2018/ISIC2018_Task1-2_Training_Input/` | 2,594 JPEGs | **1** |
| HAM10000 masks | none | — |
| ISIC2019 masks | none | — |
| PH2 / Derm7pt / any other mask set | none found | — |

**There is no ground-truth lesion mask for any of the 21,219 audited images.**

What is possible:

- Train the U-Net on the 2,594 ISIC2018 Task 1 image/mask pairs. The masks
  are genuine official ground truth, correctly paired with their inputs, and
  `data/segmentation_dataset.py::validate_mask_pair` already checks existence,
  shape match and positive-pixel ratio.
- Report segmentation quality (Dice/IoU) **on ISIC2018 Task 1**.
- Apply the trained segmentor to HAM10000/ISIC2019 at inference and report the
  effect on classification as an ablation on the audited split.

What is **not** possible and must not be claimed:

- Validated segmentation accuracy on the audited training data.
- A lesion-mask-specific dataset split on the audited rows.
- Any statement that segmentation was supervised on the images the classifier
  was trained on.

This is a genuine, reportable limitation — not a blocker to implementing the
component.

---

## 7. Image availability

A deterministic sample of 574 manifest rows (every 37th) was resolved against
the filesystem: **574 / 574 exist**. The manifest paths are relative to the
project root (e.g. `data/raw/ham10000/HAM10000_images/ISIC_0024306.jpg`) and
resolve correctly.

---

## 8. Dataset compatibility

The four datasets do not share a label space:

| Dataset | Classes | Issue |
|---|---|---|
| HAM10000 | 7 (MEL, NV, BCC, AKIEC, BKL, DF, VASC) | — |
| ISIC2018 | 7 | — |
| ISIC2019 | 8 (+ SCC, AK) | AK/SCC excluded from the 7-class head, not relabelled |
| PAD-UFES-20 | 6 (no DF, no VASC; + SCC) | excluded from the audited manifest |

The audited 7-class head is harmonisation-correct: no AK→AKIEC mapping, no
SCC→AKIEC mapping, no PAD-UFES-20 inclusion, no invented identifiers.

---

## 9. Feasibility verdict

| Target component | Feasible? | Basis |
|---|---|---|
| Image acquisition | **Yes** | 21,219 / 21,219 images resolve on disk |
| Age, Gender, Lesion Location | **Yes, with a plumbing fix** | ≥98.3 % coverage on every audited row; needs the loader + config + audited-path changes described in the gap analysis |
| Missing-value handling | **Yes** | `median_then_indicator` + `<MISSING>` token + learned missing embedding all implemented and tested |
| Train-only preprocessing fit | **Yes** | `MetadataEncoder.fit()` already refuses non-train data and is called on the train split only |
| Lesion segmentation (component) | **Yes** | U-Net complete; 2,594 real masks for training the segmentor |
| Lesion segmentation (ground truth on audited rows) | **No** | no masks exist for the audited images — report the limitation |
| Metadata-aware *comparison* | **Yes** | coverage is uniform across splits (97.7–99.7 %) |
| Train/val/test integrity | **Yes, verified** | 0 duplicate ids, 0 duplicate hashes, 0 groups or lesions spanning splits |

### Blocking items

1. **Metadata is not blocked by data availability** — the raw fields exist for
   99 %+ of audited rows. It is blocked by plumbing:
   `prepare_data_from_audited_manifest` hardcodes `has_metadata=False`, and
   `configs/dataset.yaml` restricts `metadata.source_datasets` to
   `["pad_ufes20"]`, which is not in the manifest.
2. **Segmentation ground truth on the audited rows is blocked by data
   availability.** No amount of code changes creates masks that do not exist.
   The segmentor can be trained on ISIC2018 Task 1 and applied as a general
   segmenter; its performance on the audited data can only be reported
   indirectly.
