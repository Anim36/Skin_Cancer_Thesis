# Metadata Availability Audit — the six requested clinical fields

**Purpose:** verify, against the raw source files, whether each of the six
clinical fields requested for the multimodal model actually exists in the
datasets that contribute rows to the audited manifest.

**Method:** a read-only probe over `data/raw` (52 863 files) reading every
CSV header and counting the non-empty values of every candidate column.
Nothing was imputed, estimated or fabricated.

**Date:** 2026-11-10

---

## 1. The raw sources

| Dataset | File | Rows | Columns |
| --- | --- | ---: | --- |
| HAM10000 | `data/raw/ham10000/HAM10000_images/HAM10000_metadata` | 10 015 | `image`, `dx`, `lesion_id`, `sex`, `age`, `localization` |
| ISIC 2019 | `data/raw/isic2019/ISIC_2019_Training_Metadata.csv` | 25 331 | `image`, `age_approx`, `anatom_site_general`, `lesion_id`, `sex` |
| ISIC 2018 | `data/raw/isic2018/ISIC2018_Task3_Training_LesionGroupings.csv` | 10 015 | `image`, `lesion_id`, `diagnosis_confirm_type` |
| PAD-UFES-20 | `data/raw/pad_ufes20/metadata.csv` | 2 298 | `patient_id`, `lesion_id`, `age`, `gender`, `fitspatrick`, `region`, `skin_cancer_history`, `cancer_history`, … |

**The audited manifest contains HAM10000 and ISIC 2019 only** (10 012 + 11 207
= 21 219 rows). ISIC 2018 and PAD-UFES-20 contribute **zero** rows.

## 2. Field-by-field verdict

### 2.1 Age — AVAILABLE

| Dataset | Column | Present | Distinct |
| --- | --- | --- | ---: |
| HAM10000 | `age` | 9 958 / 10 015 (99.4 %) | 18 |
| ISIC 2019 | `age_approx` | 24 894 / 25 331 (98.3 %) | 18 |
| PAD-UFES-20 | `age` | present | — |

The two source columns are different names for the same concept and are
harmonised by the alias map in `configs/dataset.yaml`.

### 2.2 Gender — AVAILABLE

| Dataset | Column | Present | Distinct |
| --- | --- | --- | ---: |
| HAM10000 | `sex` | 10 015 / 10 015 (100 %) | `male` 5 406, `female` 4 552, `unknown` 57 |
| ISIC 2019 | `sex` | 24 947 / 25 331 (98.5 %) | `male` 13 286, `female` 11 661, empty 384 |
| PAD-UFES-20 | `gender` | present | — |

### 2.3 Lesion Location — AVAILABLE (two vocabularies)

| Dataset | Column | Present | Distinct |
| --- | --- | --- | ---: |
| HAM10000 | `localization` | 10 015 / 10 015 (100 %) | 15 |
| ISIC 2019 | `anatom_site_general` | 22 700 / 25 331 (89.6 %) | 8 + empty |
| PAD-UFES-20 | `region` | present | — |

The two vocabularies are **not** the same label space, so decision D8 keeps
them apart:

| Field | Content |
| --- | --- |
| `location_ham` | the raw HAM10000 value, never remapped |
| `location_isic` | the raw ISIC 2019 value, never remapped |
| `location_normalized` | a validated harmonisation onto the ISIC2019 vocabulary |

Ambiguous HAM10000 values (`trunk`, `acral`) resolve to `<UNMAPPED>` rather
than being guessed, and the counts are reported in the run summary.

### 2.4 Lesion Duration — NOT AVAILABLE

No duration, evolution, onset or "since when" column exists in HAM10000,
ISIC 2018, ISIC 2019 **or** PAD-UFES-20. The field is structurally
unavailable and is not imputed.

### 2.5 Family History — NOT AVAILABLE

No family-history column exists in HAM10000, ISIC 2018 or ISIC 2019.

PAD-UFES-20 has `skin_cancer_history` and `cancer_history`, but these are
the **patient's own** history, not a family history. Using them as a proxy
would be a semantic substitution, not a measurement. PAD-UFES-20 is also
excluded from the audited manifest by design rule 7, so the column is out of
scope on two independent grounds.

### 2.6 Skin Type — NOT AVAILABLE in the audited datasets

No skin-type or Fitzpatrick column exists in HAM10000, ISIC 2018 or ISIC
2019.

PAD-UFES-20 has `fitspatrick`, but it is excluded from the audited manifest
by design rule 7. Skin type *could* plausibly be approximated from the
image, but that would be a fabricated clinical value, so it is not done.

## 3. Consequence for the model

The model runs on the **three fields that genuinely exist**:

```
age  ·  sex  ·  location_normalized
```

The three unavailable fields are recorded in `data/metadata.py` as
`UNAVAILABLE_FIELDS`, each with its reason, and they are reported with zero
coverage in the run summary. The thesis must state this limitation rather
than hide it.

## 4. Real coverage after the join

Measured on the audited manifest (21 219 rows):

| Quantity | Value |
| --- | ---: |
| Rows joined to a clinical source row | 21 219 / 21 219 |
| Rows carrying **usable** metadata (`has_metadata`) | 21 210 / 21 219 |
| Rows with no usable metadata | 9 |
| Encoder fitted on | the `train` partition only (15 024 rows) |
| Encoder output dimension | 17 |
| Rows carrying an **age** | 21 096 / 21 219 |
| Rows carrying a **sex** | 21 096 / 21 219 |
| Rows carrying a **usable normalised location** | 19 436 / 21 219 |

### 4.1 The encoded features

The 17 encoded dimensions are:

```
age__value, age__missing,
sex__<MISSING>, sex__<UNKNOWN>, sex__male, sex__female,
location_normalized__<MISSING>, location_normalized__<UNKNOWN>,
location_normalized__anterior torso, location_normalized__lower extremity,
location_normalized__head/neck, location_normalized__upper extremity,
location_normalized__posterior torso, location_normalized__<UNMAPPED>,
location_normalized__palms/soles, location_normalized__oral/genital,
location_normalized__lateral torso
```

The `<MISSING>`, `<UNKNOWN>` and `<UNMAPPED>` tokens are **explicit
categories**, not dropped values: the model can learn what "no sex recorded"
or "a location we refused to guess" means.

### 4.2 The location mapping, measured

| Dataset | Mapped | Unmapped | Missing | Usable |
| --- | ---: | ---: | ---: | ---: |
| HAM10000 | 8 368 / 10 012 | 1 410 | 0 | **83.6 %** |
| ISIC 2019 | 11 068 / 11 207 | 0 | 139 | **98.8 %** |

The 1 410 unmapped HAM10000 values are the ambiguous ones (`trunk`, `acral`,
and the `unknown` label). They are counted and reported rather than guessed.

The 9 rows without usable metadata are those whose source row exists but
whose clinical values are all missing or explicitly unknown.

## 5. Where this is enforced in code

| Location | What it does |
| --- | --- |
| `data/metadata.py` → `REQUESTED_FIELDS` | the six fields with their availability and reason |
| `data/metadata.py` → `AVAILABLE_FIELDS` / `UNAVAILABLE_FIELDS` | the derived split |
| `data/metadata_join.py` → `coverage["requested_fields"]` | the per-field coverage in the run summary |
| `data/metadata_join.py` → `record_has_metadata` | the explicit presence flag |
| `data/datasets.py` | emits `has_metadata` with every sample |
| `training/trainer.py` | consumes the explicit flag instead of inferring it |
| `tests/test_predefence_architecture.py` | regression tests for all of the above |
