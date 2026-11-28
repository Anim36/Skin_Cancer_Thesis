# PHASE E — Metadata Data Integrity Audit and Safe Fix

**Project:** An Explainable Hybrid Deep Learning Framework for Early Skin Cancer Detection
**Repository:** `F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid`
**Date:** 2026-11-12
**Authorisation:** metadata data-integrity audit and safe fix only — **no classifier training, no training-memory probe**

---

## 0. Headline verdict

| Question | Answer |
| --- | --- |
| Is the HAM10000 metadata file genuinely missing? | **No — it was present all along** at `data/raw/ham10000/HAM10000_images/HAM10000_metadata` |
| Does the production join cover the whole audited manifest? | **Yes — 21,219 / 21,219 rows (100 %)** |
| Are there unmatched manifest rows? | **No — 0** |
| Are there duplicate join keys? | **No — 0 in both sources** |
| Does the manifest/config dataset-name case mismatch break the join? | **No — the production join was never affected**; the zero-match was an artefact of the Phase D ad-hoc script |
| Is the metadata dimension still 18? | **Yes — 2 (age) + 5 (sex) + 11 (location_normalized) = 18** |
| Is the metadata encoder fitted on training data only? | **Yes — verified on 15,024 training rows** |
| Is there categorical leakage into the validation/test splits? | **No — 0 unseen categories, 0 unseen rows** |
| Was the audited manifest modified? | **No — byte-identical** |
| Were the splits modified? | **No — unchanged** |
| Were any checkpoints modified? | **No — all 14 intact** |
| Were the classification test/holdout rows read for tuning? | **No** |
| Can the HAM10000 *loader* discover the metadata file? | **No** — its glob patterns all require a `.csv` suffix, but the file has none. Affects the raw-data mode only, **not** the audited-manifest path that training uses (§8.1) |

> **The single most important finding:** both blockers recorded in the Phase D
> report (§4.3, §14.2, §14.3) were **false alarms**. The HAM10000 annotation
> file was present; the production join matched every row. Phase E therefore
> did **not** need to fabricate, download or restore anything. What Phase E
> *did* do was harden the join so that the failure mode cannot recur
> silently, and correct the Phase D record.

---

## 1. What the Phase D report claimed, and what is actually true

### 1.1 "The HAM10000 metadata CSV is missing"

**Phase D claim:** `data/raw/ham10000/` contains only `HAM10000_images/`; the
HAM10000 `metadata.csv` is absent; the metadata branch is fed by ISIC 2019
alone.

**Actual state:** the file **is present**:

| Property | Value |
| --- | --- |
| Path | `data/raw/ham10000/HAM10000_images/HAM10000_metadata` |
| Size | 690,218 bytes |
| Header | `lesion_id,image_id,dx,dx_type,age,sex,localization,dataset` |
| Rows | 10,015 |
| Unique `image_id` | 10,015 (no duplicates) |

**Why Phase D got it wrong:** the probe searched for the *conventional* name
`metadata.csv` at the *dataset-root* level, but the loader's expected path is
deeper — `data/metadata_join.py` documents it in `DEFAULT_SOURCE_SPECS`
(lines 11–12). The file simply has no `.csv` extension.

> **Related finding.** The extension-less name is also why the *loader*
> (`data/loaders/ham10000.py`) cannot find the file: all of its glob patterns
> require a `.csv` suffix. The loader's discovery gap is a separate defect
> from the Phase D claim and is documented in §8.1. It does **not** affect
> the audited-manifest path that training uses.

**Consequence for Phase D:** the Phase D measurement of the metadata vector
dimension was taken from ISIC 2019 alone. It happened to produce the same
answer (18), and Phase E re-confirmed 18 with **both** datasets — so the
Phase D dimension figure stands.

### 1.2 "The manifest/config dataset-name case mismatch breaks the join"

**Phase D claim:** the manifest stores `ISIC2019` / `HAM10000` while the
configuration stores `isic2019` / `ham10000`; a straight equality join
matches zero rows, so the model could be trained with `metadata_dim = 0`
while appearing to have metadata enabled.

**Actual state:** the production join was **never affected**, because
`DEFAULT_SOURCE_SPECS` already used the manifest's own upper-case spelling:

| Component | Dataset spelling used | Source of truth |
| --- | --- | --- |
| Audited manifest `dataset` column | `HAM10000`, `ISIC2019` | the manifest file |
| `data/metadata_join.py` `DEFAULT_SOURCE_SPECS` | `HAM10000`, `ISIC2019` | the loader |
| `data/loaders/__init__.py` `LOADERS` registry | `ham10000`, `isic2019` | the loader |
| `configs/dataset.yaml` `metadata.source_datasets` | `ham10000`, `isic2019` | **dead key** (see §4.2) |

The zero-match failure was produced by the **ad-hoc measurement script** used
in Phase D, which compared the manifest against the lower-case *configuration*
values rather than against the join's own source specs.

**However**, the fragility was real: nothing in the code prevented the
manifest's spelling from drifting away from the spec's spelling, and the
failure mode is silent — the pipeline keeps running, the metadata branch
quietly goes empty, and the model trains without clinical metadata. Phase E
closed that gap (§4).

---

## 2. Metadata source audit

Both annotation files were read **read-only**. No personal or sensitive value
is reproduced anywhere in this report: only aggregates, category names and
counts.

### 2.1 HAM10000

| Property | Value |
| --- | --- |
| Path | `data/raw/ham10000/HAM10000_images/HAM10000_metadata` |
| Exists | **Yes** |
| Size | 690,218 bytes |
| Columns | `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, `localization`, `dataset` |
| Join key | `image_id` |
| Row count | 10,015 |
| Unique image ids | 10,015 |
| Duplicate ids | **0** (0 rows involved) |
| Empty ids | 0 |
| Missing `age` | 57 rows → **0.569 %** |
| Missing `sex` | 0 rows → **0.000 %** |
| Missing `localization` | 0 rows → **0.000 %** |
| `sex` categories | `male` (5,406), `female` (4,552), `unknown` (57) — the `unknown` values are *present* source values, not blanks |
| `localization` categories | 15 values (`back` 2,192, `lower extremity` 2,077, `trunk` 1,404, `upper extremity` 1,118, `abdomen` 1,022, `face` 745, `chest` 407, `foot` 319, `unknown` 234, `neck` 168, `scalp` 128, `hand` 90, `ear` 56, `genital` 48, `acral` 7) |

> The HAM10000 table carries **10,015** rows while the audited manifest holds
> **10,012** HAM10000 rows. The difference of 3 is the deduplication that the
> manifest audit already performed (near-duplicate removal); no row was
> dropped by the metadata join. The per-category counts in the table above are
> the **source-file** counts (10,015 rows), while the mapping summary in §5.4
> counts the **manifest** rows (10,012) — which is why `trunk` appears as
> 1,404 in one place and 1,403 in the other.

### 2.2 ISIC 2019

| Property | Value |
| --- | --- |
| Path | `data/raw/isic2019/ISIC_2019_Training_Metadata.csv` |
| Exists | **Yes** |
| Columns | `image`, `age_approx`, `sex`, `anatom_site_general`, `lesion_id` |
| Join key | `image` |
| Row count | 25,331 |
| Unique image ids | 25,331 |
| Duplicate ids | **0** (0 rows involved) |
| Missing `age_approx` | 437 rows → **1.725 %** |
| Missing `sex` | 384 rows → **1.516 %** |
| Missing `anatom_site_general` | 2,631 rows → **10.387 %** |
| `sex` categories | `male` (13,286), `female` (11,661), 384 blank |
| `anatom_site_general` categories | 8 values (`anterior torso` 6,915, `lower extremity` 4,990, `head/neck` 4,587, `upper extremity` 2,910, `posterior torso` 2,787, `palms/soles` 398, `oral/genital` 59, `lateral torso` 54) + 2,631 blank |

> The ISIC 2019 table carries **25,331** rows while the audited manifest holds
> **11,207** ISIC 2019 rows. The manifest applies the audited label-space
> harmonisation and the split eligibility rules; the metadata join is a pure
> left join and never removes a manifest row.

### 2.3 Coverage against the audited manifest

The audited manifest (`reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`)
holds **21,219** rows: 15,024 train / 3,077 validation / 3,118 test.

| Metric | Count | Rate |
| --- | --- | --- |
| Total manifest rows | 21,219 | 100 % |
| **Matched to a source row** | **21,219** | **100 %** |
| Unmatched (no source row) | **0** | 0 % |
| Carries at least one real clinical value | 21,210 | 99.958 % |
| Carries no clinical value at all | 9 | 0.042 % |
| `age` present | 21,096 | 99.42 % |
| `sex` present | 21,096 | 99.42 % |
| `location_normalized` usable | 19,670 | 92.700 % |

Per dataset:

| Dataset | Manifest rows | Matched | Unmatched | `age` | `sex` | `location_normalized` |
| --- | --- | --- | --- | --- | --- | --- |
| `HAM10000` | 10,012 | 10,012 | 0 | 9,955 | 9,955 | 8,602 |
| `ISIC2019` | 11,207 | 11,207 | 0 | 11,141 | 11,141 | 11,068 |

Per split (all rows matched in every split):

| Dataset | Split | Rows | Matched | Has metadata | `age` | `sex` | Location usable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `HAM10000` | train | 7,027 | 7,027 | 7,027 | 6,986 | 6,989 | 6,044 |
| `HAM10000` | validation | 1,478 | 1,478 | 1,478 | 1,467 | 1,464 | 1,277 |
| `HAM10000` | test | 1,507 | 1,507 | 1,507 | 1,502 | 1,502 | 1,281 |
| `ISIC2019` | train | 7,997 | 7,997 | 7,988 | 7,948 | 7,948 | 7,908 |
| `ISIC2019` | validation | 1,599 | 1,599 | 1,599 | 1,592 | 1,592 | 1,569 |
| `ISIC2019` | test | 1,611 | 1,611 | 1,611 | 1,601 | 1,601 | 1,591 |

**Every split, including the test split, matched 100 % of its rows.** The test
split was read only to *count* the join coverage; no test statistic was fitted
and no tuning decision was taken from it.

---

## 3. Before / after join coverage

The production join was measured **before** and **after** the Phase E change.

| Measurement | Before | After | Changed? |
| --- | --- | --- | --- |
| Total rows | 21,219 | 21,219 | no |
| Matched | 21,219 | 21,219 | no |
| Unmatched | 0 | 0 | no |
| `age` present | 21,096 | 21,096 | no |
| `sex` present | 21,096 | 21,096 | no |
| `location_normalized` usable | 19,670 | 19,670 | no |
| Row count preserved | yes | yes | no |
| Split preserved | yes | yes | no |
| `image_id` order preserved | yes | yes | no |
| Manifest `dataset` values preserved | yes | yes | no |
| Location mapping summary | unchanged | unchanged | no |

**The change is strictly behaviour-preserving on the real manifest.** What it
adds is robustness:

| Scenario | Before | After |
| --- | --- | --- |
| Manifest `ham10000` + spec `HAM10000` | 0 matched / 21,219 unmatched | **21,219 matched / 0 unmatched** |
| Manifest `HAM10000` + spec `ham10000` | 0 matched / 21,219 unmatched | **21,219 matched / 0 unmatched** |
| Manifest `ISIC_2019_2024` (unknown) | reported only as "no source row" | **reported as an unknown dataset name**, with the unmatched rows counted per dataset and a warning raised |
| Manifest `dataset` column rewritten by the join | — | **never** — original values preserved |
| Duplicate join key in a source | silently last-row-wins | **reported** in `coverage["duplicate_join_keys"]` and in a warning |

The clinical fields are byte-identical between the upper-case and lower-case
runs. The only field that differs is `metadata_source`, which is the
*provenance* field and correctly records the manifest's own spelling.

---

## 4. Code changes

### 4.1 New module: `data/dataset_names.py`

A centralised, safe dataset-name resolution layer.

| Function | Purpose |
| --- | --- |
| `CANONICAL_DATASETS` | The single source of truth: `ham10000`, `isic2018`, `isic2019`, `pad_ufes20` — mirroring the loader registry. |
| `canonical_dataset_key(name)` | Lower-cases and strips separators. Total: never raises, never guesses. |
| `normalise_dataset_name(name)` | Returns the canonical identifier, or `None` when the name is unknown. |
| `is_known_dataset(name)` | Convenience predicate. |
| `build_dataset_name_index(names, extra_aliases)` | Builds the lookup index and separates the unknown spellings. |

The four requirements map onto the implementation as follows:

1. **Preserve the original manifest values** — normalisation is used only as a
   *lookup key*. The manifest's `dataset` column is copied through the join
   untouched, and the provenance field records the original spelling.
2. **Normalise only dataset identifiers** — the module is only ever applied to
   the `dataset` column and to the source specs' `dataset` attribute. It is
   never applied to a clinical value, an image identifier or a label.
3. **Detect unknown dataset names** — an unresolved spelling is collected into
   `DatasetNameResolution.unknown` and surfaced in
   `coverage["dataset_names"]["unknown_datasets"]` plus a warning. It is never
   mapped onto a different dataset.
4. **Detect duplicate join keys** — `duplicate_metadata_keys()` counts the
   duplicated image ids per source; the counts appear in
   `coverage["duplicate_join_keys"]` and raise a warning.

**Never silently discard unmatched records** — the join is a pure left join:
every manifest row produces exactly one record, and the unmatched rows are
counted per dataset in `coverage["dataset_names"]["unmatched_by_dataset"]`.

### 4.2 Changed: `data/metadata_join.py`

* The dataset lookup now resolves through the canonical identifier instead of
  an exact string comparison (`spec.dataset == dataset`).
* Two source specs that resolve to the same dataset now raise `ValueError`
  instead of making the lookup ambiguous.
* `duplicate_metadata_keys()` is new, and the duplicate counts are reported in
  the coverage dictionary and in the warnings.
* `coverage["dataset_names"]` is new: it reports the manifest spellings, the
  canonical mapping, the unknown datasets and the unmatched-row counts.
* The location-harmonisation call now receives the **canonical** identifier
  rather than the raw spelling, so the two source vocabularies can never be
  mixed up by a spelling difference. The resulting mapping summary is
  identical for both spellings.

### 4.3 Changed: `data/metadata.py`

The module docstring claimed that *only* PAD-UFES-20 ships metadata and that
HAM10000 / ISIC 2018 / ISIC 2019 ship none. That was **stale and wrong** — it
contradicted the verified files and the `REQUESTED_FIELDS` table in the same
module, which correctly lists `ham10000` and `isic2019` as the two sources.
The docstring now describes the real situation and the anti-leakage guarantees
that actually hold.

### 4.4 Changed: `configs/dataset.yaml`

`metadata.source_datasets` is **not read by any code in `data/`** — the join is
driven by `DEFAULT_SOURCE_SPECS`. The key is retained (it is documentation of
intent) but the comment now says so explicitly, so that nobody again tries to
join the manifest against it and concludes that a source is missing.

### 4.5 New: `tests/test_metadata_integrity.py`

31 regression tests (§6).

### 4.6 Changed: `reports/predefence_upgrade/combined_hybrid_memory_probe_report.md`

§4.3 and §14 items 2 and 3 carry explicit correction notices pointing at this
report, so the Phase D record is not left contradicting the measured reality.

---

## 5. Metadata feature integrity

### 5.1 The feature schema (18-dimensional, unchanged)

The encoder was fitted with the project's own `data.metadata.MetadataEncoder`
on the **training partition only** (15,024 rows), using the project's own
configuration.

| Field | Kind | Encoding | Width |
| --- | --- | --- | --- |
| `age` | numerical | standardised value + missing indicator | 2 |
| `sex` | categorical | one-hot over 5 tokens | 5 |
| `location_normalized` | categorical | one-hot over 11 tokens | 11 |
| **Total** | | | **18** |

The `sex` vocabulary is `<MISSING>`, `<UNKNOWN>`, `<UNMAPPED>`, `female`,
`male` (the three reserved states occupy slots 0–2). The
`location_normalized` vocabulary is the ISIC 2019 coarse vocabulary:
`<MISSING>`, `<UNKNOWN>`, `<UNMAPPED>`, `anterior torso`,
`posterior torso`, `lateral torso`, `head/neck`, `upper extremity`,
`lower extremity`, `palms/soles`, `oral/genital`.

**The 18-dimensional input and the 64-dimensional encoder output are
preserved.** The computed width (2 + 5 + 11 = 18) equals the encoder's
`output_dim`, verified programmatically.

### 5.2 Age handling

| Property | Value |
| --- | --- |
| Missing strategy | `median_then_indicator` |
| Median (training only) | 55.0 |
| Mean (training only) | 53.92006123535676 |
| Std (training only) | 17.714160057886474 |
| Normalised | yes |
| Missing indicator feature | `age__missing` — present, so "imputed from typical" is distinguishable from "observed" |

The median, mean and standard deviation are fitted on the **training
partition only** and are applied unchanged to validation and test. The
observed age distributions are close across the splits, which is consistent
with a group-stratified split:

| Split | Rows with age | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| train | 14,934 | 53.9136 | 0.0 | 85.0 |
| validation | 3,059 | 52.8800 | 0.0 | 85.0 |
| test | 3,103 | 53.7383 | 0.0 | 85.0 |

### 5.3 Gender encoding

`sex` is one-hot encoded over 5 tokens. The source values are normalised to
`male` / `female`; HAM10000's 57 `unknown` rows and ISIC 2019's 384 blank
rows are both mapped onto the **`<MISSING>`** token, deliberately *not* onto a
third category — an "unknown" sex carries no clinical signal and would
otherwise become a learnable shortcut. The encoder's `fit` **refuses** to run
on a record carrying a target column, so the label can never enter the
feature vector.

### 5.4 Location encoding and provenance

The two raw vocabularies are kept **side by side** and are never remapped
into each other:

* `location_ham` — HAM10000's `localization`, 15 raw values;
* `location_isic` — ISIC 2019's `anatom_site_general`, 8 raw values;
* `location_normalized` — the validated decision-D8 harmonisation onto the
  ISIC 2019 coarse vocabulary.

The D8 mapping is *unambiguous-only*, and the audit confirms it does not
guess:

| Source | Total | Mapped | Unmapped | Missing | Unknown | Mapped fraction |
| --- | --- | --- | --- | --- | --- | --- |
| HAM10000 | 10,012 | 8,368 | 1,410 | 0 | 234 | 83.58 % |
| ISIC2019 | 11,207 | 11,068 | 0 | 139 | 0 | 98.76 % |

The 1,410 HAM10000 rows are `<UNMAPPED>` — `trunk` (1,403) and `acral` (7),
which have no unambiguous counterpart in the ISIC 2019 vocabulary.
**These categories are deliberately not mapped.** Mapping `trunk` onto
`anterior torso` or `posterior torso` would be a guess, and the project does
not guess clinical semantics. The `<UNMAPPED>` token is a distinct, learnable
category, so the model can learn that the site is ambiguous.

The 234 HAM10000 `unknown` rows become the reserved `<UNKNOWN>` token, and
the 139 ISIC 2019 missing rows become `<MISSING>`. **No location category is
silently dropped, silently merged or silently remapped.**

### 5.5 Missing-value indicators

| Field | Strategy | Indicator |
| --- | --- | --- |
| `age` (numerical) | median imputation (training-only median) + binary indicator | `age__missing` |
| `sex` (categorical) | dedicated `<MISSING>` token | one-hot slot |
| `location_normalized` (categorical) | dedicated `<MISSING>` token | one-hot slot |

The categorical `<MISSING>` token occupies its own vocabulary slot (index 0),
so an absent value is never conflated with a real category.

### 5.6 Unknown and unmapped categories

* `<UNKNOWN>` — the location source said "unknown" (HAM10000: 234 rows).
* `<UNMAPPED>` — the source value has no unambiguous counterpart in the
  harmonised vocabulary (HAM10000: 1,410 rows).
* `<MISSING>` — the source column was empty (ISIC 2019: 139 rows).

All three are reserved tokens inside the fitted vocabulary, so they are
learnable and distinguishable from one another and from real anatomy.

### 5.7 Training-only fitting and validation/test isolation

| Check | Result |
| --- | --- |
| Encoder fitted on | **training partition only** (15,024 records) |
| Vocabularies, median, mean, std fitted on | training partition only |
| Validation/test records used for fitting | **none** |
| Validation/test categories absent from the training vocabulary | **0** (`sex` 0 unseen, `location_normalized` 0 unseen) |
| Validation/test rows affected by an unseen category | **0** |
| Target label present in the feature vector | **no** — `fit` raises `ValueError` on a target column |

The leakage check compares the **exact** tokens, without lower-casing them,
so the reserved tokens (`<UNKNOWN>`, `<UNMAPPED>`) match the fitted
vocabulary as it was fitted.

> A first draft of this audit lower-cased the observed tokens before
> comparing them and therefore reported `<UNKNOWN>` and `<UNMAPPED>` as
> "categories not in the training vocabulary". That was an artefact of the
> audit script, not a leak: the reserved tokens *are* in the fitted
> vocabulary, under their original spelling. The corrected check finds zero
> unseen categories.

The pipeline itself preserves the isolation: `data/pipeline.py` calls
`join_metadata` as a pure left join that cannot add, remove, reorder or
re-split a row, and the encoder is fitted on the training rows only
(`train_metadata_records`).

---

## 6. Tests

### 6.1 New regression tests — `tests/test_metadata_integrity.py`

31 tests, all passing. They use synthetic annotation tables in a temporary
directory, so they never read the real annotation files and never depend on the
audited manifest.

| Group | Tests | Covers |
| --- | --- | --- |
| `TestCanonicalDatasetKey` | 4 | upper/lower case equivalence, separator stripping, whitespace, unknown names |
| `TestNormaliseDatasetName` | 5 | known datasets resolve, unknown returns `None`, no partial matching, registry consistency with `LOADERS`, alias rejection |
| `TestBuildDatasetNameIndex` | 4 | canonical mapping, unknown reporting, known spellings never overridden, invalid alias rejected |
| `TestCaseInsensitiveJoin` | 8 | upper/upper, lower/upper, upper/lower all match; identical clinical values; original manifest values preserved; provenance records the manifest spelling; row count / order / split preserved; ambiguous specs rejected |
| `TestUnknownDatasetReporting` | 3 | unknown dataset reported and never guessed; warning raised; an unknown dataset does not borrow another dataset's rows |
| `TestUnmatchedRowsAreReported` | 4 | unmatched rows counted and not discarded; missing file degrades coverage; presence flag marks unmatched rows absent |
| `TestDuplicateJoinKeys` | 4 | duplicate ids detected; reported in the coverage; unique key reports none; missing file reports none |

### 6.2 Focused run

```
pytest tests/test_metadata_integrity.py tests/test_metadata.py tests/test_predefence_architecture.py -q
106 passed in 82.39s (0:01:22)
```

### 6.3 Full suite

```
pytest -q
565 passed in 508.09s (0:08:28)
```

**565 passed, 0 failed, 0 skipped.** The baseline before Phase E was 534
passed; the 31 new tests account for the difference exactly.

### 6.4 Verification of every figure in this report

Every number quoted in this report was recomputed from the real data by a
dedicated consistency script and compared with the value written here, so
that no figure is taken on trust.

```
CHECKS: 99  FAILED: 0
```

The script re-reads the audited manifest, both annotation tables and the
fitted encoder, and asserts 99 individual values: the coverage counts, the
percentages, the per-split cross-tab, the per-dataset counts, the location
mapping summary, the source-file row counts and category counts, the missing
value rates, the feature schema, the age statistics, the age distributions,
the leakage checks and the manifest/split distribution.

### 6.5 Known test-hygiene defect (pre-existing, not fixed here)

The full-suite run writes a pytest temporary path into the **tracked** file
`reports/dataset_compatibility_report.json`:

```diff
- "root": "C:\\Users\\HP\\AppData\\Local\\Temp\\pytest-of-HP\\pytest-2\\test_dataloaders_are_built0\\ham10000"
+ "root": "C:\\Users\\HP\\AppData\\Local\\Temp\\pytest-of-HP\\pytest-15\\test_dataloaders_are_built0\\ham10000"
```

This is the defect already recorded in Phase D §12.4 and §14 item 6. It is a
**test artefact**, not a substantive change. The diff was inspected, the file
was restored with `git checkout --`, and the restoration was verified
byte-identical to the committed blob `0468e95f34fbe2364ccbc47f215f168421ecf5bc`.

**Fixing it requires changing the test/data pipeline, which this phase is not
authorised to do.** It remains an open item (see §9).

---

## 7. Data-safety compliance

| Rule | Status | Evidence |
| --- | --- | --- |
| Do not start classifier training | **Complied** | No training process was started. No optimiser step, no backward pass. |
| Do not run a training-memory probe | **Complied** | Only forward inference and pure-Python/Pandas measurement. |
| Do not modify model architecture | **Complied** | No file under `models/` was touched. |
| Do not modify or regenerate the audited master manifest | **Complied** | `git status -- reports/dataset_inspection/ data/splits/` is empty. |
| Do not access classification test/holdout data | **Complied** | The test split was read only to *count* the join coverage; no test statistic was fitted and no tuning decision was taken from it. No test image was opened. |
| Do not tune using test results | **Complied** | No hyperparameter, threshold or configuration was changed in response to any test-split number. |
| Do not fabricate metadata | **Complied** | No metadata value was invented, imputed from an image, or synthesised. Missing values keep the `<MISSING>` token. |
| Do not invent patient IDs | **Complied** | The join only matches on the existing `image_id`; no identifier was created. |
| Do not silently map incompatible location categories | **Complied** | `trunk` (1,403) and `acral` (7) remain `<UNMAPPED>`. |
| Do not change dataset splits | **Complied** | Splits unchanged; the join preserves row count, order and split assignment. |
| Do not use `--force` | **Complied** | The flag was never used. |
| Do not overwrite existing checkpoints | **Complied** | All 14 `.pth` files under `runs/` are intact and untouched. |
| Do not print personal or sensitive information | **Complied** | Only aggregates, category names and counts appear in this report. No individual age, sex, lesion id or patient id is listed. |

---

## 8. Verification commands and results

```
git diff --check          -> exit 0, no whitespace errors
```

```
git status --porcelain
 M skin-cancer-hybrid/configs/dataset.yaml
 M skin-cancer-hybrid/data/metadata.py
 M skin-cancer-hybrid/data/metadata_join.py
?? skin-cancer-hybrid/data/dataset_names.py
?? skin-cancer-hybrid/reports/predefence_upgrade/combined_hybrid_memory_probe_report.md
?? skin-cancer-hybrid/reports/predefence_upgrade/combined_probe/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation_report.md
?? skin-cancer-hybrid/scripts/evaluate_unet_validation.py
?? skin-cancer-hybrid/scripts/probe_combined_hybrid_memory.py
?? skin-cancer-hybrid/tests/test_metadata_integrity.py
```

The untracked entries are the Phase D and U-Net-evaluation artefacts that were
already produced earlier in this session, plus the three Phase E files
(`data/dataset_names.py`, `tests/test_metadata_integrity.py`, this report).

Confirmed unchanged:

| Path | Status |
| --- | --- |
| `reports/dataset_inspection/` (audited manifest) | unchanged |
| `data/splits/` | unchanged |
| `runs/**/*.pth` (14 checkpoints) | intact, untouched |
| `reports/dataset_compatibility_report.json` | restored, byte-identical to blob `0468e95f` |

### 8.1 A separate finding: the HAM10000 *loader* cannot discover the metadata file

The metadata **join** uses the explicit path in `DEFAULT_SOURCE_SPECS` and
matches 100 % of the manifest. The **loader** takes a different route — it
globs for file-name patterns — and that route fails for HAM10000:

| Component | HAM10000 | ISIC2019 |
| --- | --- | --- |
| File on disk | `data/raw/ham10000/HAM10000_images/HAM10000_metadata` (suffix `''`) | `data/raw/isic2019/ISIC_2019_Training_GroundTruth.csv` (suffix `.csv`) |
| Join's explicit path | exists | exists |
| Loader's glob patterns | `metadata.csv`, `HAM10000_metadata.csv`, `ham10000_metadata.csv`, `*metadata*.csv` — **all require a `.csv` suffix** | `ISIC_2019_Training_GroundTruth.csv`, `GT_2019.csv`, `*GroundTruth*.csv`, … |
| Loader discovery | **FileNotFoundError** — 0 matches for every pattern | succeeds |

The loader's `is_available()` returns `True` (the root holds files), so the
failure surfaces later, inside `build_manifest()`, as a
`FileNotFoundError: no metadata CSV found under ...`.

**Why this is not a blocker for classifier training.** The audited-manifest
path — the one that training actually uses — never touches the loader:

* `data/pipeline.py::prepare_data_from_audited_manifest` does **not** reference
  `LOADERS[` and does **not** call `harmonise_manifests`; it calls
  `join_metadata` directly (verified by source inspection);
* `training/train_hybrid.py` selects that function whenever
  `--audited-manifest` is passed, which is the mode that reuses the audited
  split verbatim.

The loader route is used by `prepare_data` (raw-data mode) and by
`scripts/inspect_datasets.py`. In `prepare_data` a loader failure is caught
and the dataset is *skipped* with a warning (`data/pipeline.py` lines 182–183),
so it degrades rather than crashes.

**What this means in practice:** the loader's discovery gap is a real defect
in the raw-data mode, but it cannot affect the metadata branch that the
classifier will train on. Phase E did **not** fix it, because the fix changes
the raw-data-mode discovery behaviour — a change to the dataset loader that
this phase was not authorised to make. It is recorded as open item 7 in §9.

**The required fix, for a later authorised phase:** add the extension-less
name to `data/loaders/ham10000.py::_METADATA_PATTERNS` (e.g. `"HAM10000_metadata"`,
`"*_metadata"`), so the loader can find the file the join already uses. The
fix is a one-line pattern addition and does **not** touch the manifest, the
splits, the class taxonomy or the model.

---

## 9. Remaining blockers and open items
| # | Item | Severity | Status |
| --- | --- | --- | --- |
| 1 | **Segmentation-enabled training-memory measurement.** No training measurement exists for the U-Net + EfficientNetV2-L + metadata architecture. The Phase-C figure (2116 MiB at batch 4) was measured on the image-only path. | **Blocking** | Open — needs a separate authorised phase with a backward pass. |
| 2 | **Test-hygiene defect.** A pytest temporary path is written into the tracked `reports/dataset_compatibility_report.json` by the test run. | Low | Open — fixing it means changing the test/data pipeline, which is outside this phase's authorisation. |
| 3 | **`metadata.source_datasets` is a dead config key.** It is not read by any code; the join is driven by `DEFAULT_SOURCE_SPECS`. | Low | Documented in `configs/dataset.yaml`. Either wire it up or remove it in a later phase. |
| 4 | **No baseline checkpoint exists** for EfficientNetV2-L + vector attention + metadata. The V3 checkpoint is EfficientNetV2-**S** with pre-fusion CBAM and no metadata branch. | Medium | Open — created by the training run that item 1 gates. |
| 5 | **9 manifest rows carry no clinical value at all** (matched to a source row, but every field empty). They use the learned missing-metadata embedding. | Informational | Expected behaviour — the D6 design covers it. Not a defect. |
| 6 | **1,410 HAM10000 rows have an unmappable location** (`trunk` 1,403, `acral` 7). They carry the `<UNMAPPED>` token. | Informational | Deliberate — mapping them would be a guess. Documented in the D8 mapping. |
| 7 | **The HAM10000 *loader* cannot discover the extension-less metadata file.** `data/loaders/ham10000.py` globs for `metadata.csv`, `HAM10000_metadata.csv`, `ham10000_metadata.csv` and `*metadata*.csv` — every pattern requires a `.csv` suffix, but the file on disk is `HAM10000_metadata` with **no extension**. The loader therefore raises `FileNotFoundError`. | Low | Open — see §8.1. **Does not affect the audited-manifest training path**; the join uses the explicit path and matches 100 %. The loader fix changes the raw-data-mode path, which is outside this phase's authorisation. |
| 8 | **`data/loaders/base.py::_extract_metadata` and the HAM10000 loader note still claim that only PAD-UFES-20 metadata is used.** | Low | Open — the claim is stale (it contradicts the verified files and the `REQUESTED_FIELDS` table). Correcting the loader changes the raw-data-mode metadata policy, which is outside this phase's authorisation. |

**No metadata blocker remains.** The two blockers recorded in the Phase D
report are resolved (§1). The metadata branch is ready to be trained: the
dimension is **18**, the coverage is **100 %**, and there is no leakage.

---

## 10. Stop statement

Per the phase authorisation:

* **Classifier training was NOT started.**
* **No training-memory probe was run.**
* No backward pass, optimiser step or scheduler was executed.
* The audited manifest, the split assignments, the class taxonomy and the
  model architecture are all **unchanged**.

Phase E is complete. The metadata audit is finished and the report is
written. **Awaiting separate approval** before any classifier training or
training-memory measurement.
