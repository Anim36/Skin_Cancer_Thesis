# Final Report — Dataset Loader Fixes (Sections A–G)

**Project:** `Anim36/Skin_Cancer_Thesis` → `skin-cancer-hybrid`
**Date:** 2026-11-29
**Scope:** Two dataset loaders plus label-mapping hardening, per the MASTER PROMPT deliverables:
(A) ISIC 2018 one-hot label support, (B) PAD-UFES-20 diagnostic column recognition + metadata normalization,
(C) PAD-UFES-20 label aliases, (D) SCC never folded into AKIEC, (E) regression tests, (F) test suite green,
(G) unique-named validation report.

---

## Section A — ISIC 2018 one-hot label support

**File:** `data/loaders/isic2018.py`

ISIC 2018 Task 3 ground truth ships in either a long format (`image, diagnosis`) or a wide one-hot format
(`image, MEL, NV, BCC, AKIEC, BKL, DF, VASC`). The loader now handles both.

### Changes

- Added class attribute `ONE_HOT_CLASSES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")` — the seven canonical ISIC 2018 class columns (SCC excluded, consistent with the unified head).
- Added instance attribute `self._one_hot_columns` to hold the resolved one-hot column names per discovery run.
- `_find_metadata_file`: now treats a CSV whose header contains all seven `ONE_HOT_CLASSES` columns as a valid classification ground truth, even without a `diagnosis`/`dx`/`label` column.
- `_detect_label_column`: when no explicit label column exists but all canonical one-hot columns are present, populates `self._one_hot_columns` and returns `""` to signal one-hot decoding.
- `_discover`: branches to `_rows_from_one_hot_format` when `self._one_hot_columns` is set; otherwise uses the long-format path unchanged.
- Added `_rows_from_one_hot_format`: decodes each row to exactly one class. Rows with no active class are skipped; rows with **more than one active class raise a `RuntimeError`** rather than silently folding two medically distinct classes into one.

### Validation (regression test `test_reads_one_hot_format`)

Synthetic one-hot tree with all seven classes → manifest has 7 samples, native label set equals exactly `{MEL, NV, BCC, AKIEC, BKL, DF, VASC}`.

---

## Section B — PAD-UFES-20 diagnostic column recognition

**File:** `data/loaders/pad_ufes20.py`

PAD-UFES-20 metadata may carry the diagnosis under `dx`, `diagnostic`, `diagnosis`, or `dx_type`. The loader now recognises all of them.

### Changes

- Extended `label_columns` from `("dx",)` to `("dx", "diagnostic", "diagnosis", "dx_type")`.
- `_detect_label_column` iterates the candidate list and returns the first column present in the metadata frame, raising a clear error listing available columns if none match.

### Validation (regression test `test_reads_diagnostic_column`)

Synthetic tree with a `diagnostic` column → manifest loads 3 samples, native label set `{MEL, NV, BCC}`.

---

## Section C — PAD-UFES-20 metadata field normalization

**File:** `data/loaders/pad_ufes20.py`

PAD-UFES-20 distributions ship alternate clinical field names (`gender`/`region`/`history` instead of canonical `sex`/`localization`/`skin_cancer_history`). These are now remapped in place.

### Changes

- Added `METADATA_FIELD_ALIASES` mapping canonical fields to their native aliases:
  - `age` → (`age`,)
  - `sex` → (`sex`, `gender`)
  - `localization` → (`localization`, `region`, `anatomic_site`)
  - `skin_cancer_history` → (`skin_cancer_history`, `history`)
- Added `_normalize_metadata_columns`: renames the first present alias to each canonical field, so downstream extraction always finds `CLINICAL_FIELDS`.
- `_discover` calls `_normalize_metadata_columns` before metadata extraction.

### Validation (regression test `test_alternate_metadata_field_names_are_remapped`)

Synthetic tree using `gender`/`region`/`history` → all records have `has_metadata == True`, and `metadata["sex"] == "Male"`, `metadata["localization"] == "face"`, `metadata["skin_cancer_history"] == "no"`.

---

## Section D — PAD-UFES-20 label aliases in `DEFAULT_ALIASES`

**File:** `data/label_mapping.py`

PAD-UFES-20 native codes `ACK` (actinic keratosis), `NEV` (nevus), `SEK` (seborrheic keratosis) now resolve to canonical `AKIEC`, `NV`, `BKL` respectively.

### Changes

- Merged PAD-UFES-20 aliases into the existing single `AKIEC`, `BKL`, `NV` entries of `DEFAULT_ALIASES` (`ack`, `sek`, `nev` appended to the respective alias lists), replacing the earlier duplicate-key structure that broke alias resolution.
- `SCC` keeps its own entry (`scc`, `squamous cell carcinoma`, `squamous_cell_carcinoma`) and is never merged into `AKIEC`.

### Validation (`pad_aliases` section of the validation report)

- `ack_resolves_to_akiec`: true
- `nev_resolves_to_nv`: true
- `sek_resolves_to_bkl`: true
- `scc_excluded`: true

---

## Section E — SCC never folded into AKIEC

**Files:** `data/label_mapping.py`, `data/loaders/pad_ufes20.py`, `data/loaders/isic2018.py`, `data/loaders/isic2019.py`

This is the medically critical invariant of the whole change set: SCC (invasive squamous cell carcinoma) and AKIEC (pre-invasive actinic keratosis / intraepithelial carcinoma) are distinct classes and must never be silently merged.

### Guarantees enforced

1. `LabelMapping.to_unified("SCC")` returns `None`; `to_unified_index("SCC")` returns `-1`.
2. `SCC` is always listed in `excluded_labels`, never in `native_to_unified`.
3. `AKIEC` preserves its own unified index (`AKIEC` → index 3 in `UNIFIED_CLASSES`).
4. SCC is retained in the manifest (native label preserved, `class_index == -1`) — excluded from unified-head training, not discarded, not remapped.
5. `resolve_dataset_class_list(..., include_scc=True)` produces the 8-class space (`UNIFIED_PLUS_SCC_CLASSES`) for datasets that contain SCC; `False` produces the 7-class space with SCC excluded.

### Validation

- `label_mapping.scc_excluded`: true
- `label_mapping.scc_to_unified_index`: -1
- `label_mapping.scc_to_unified`: true (i.e. `to_unified("SCC") is None`)
- `label_mapping.akiec_index_preserved`: true
- `label_mapping.unmapped_labels`: `[]`
- `scc_never_folded_into_akiec`: true (top-level report flag)
- Regression test `test_scc_is_excluded_not_merged` asserts all of the above.

---

## Section F — Regression tests

**File:** `tests/test_datasets.py`

Three new regression tests added, all passing:

| Test | Covers |
|------|--------|
| `TestISIC2018Loader.test_reads_one_hot_format` | Section A — one-hot ground truth decodes to one class per row, exactly 7 samples, correct native labels |
| `TestPADUFES20Loader.test_reads_diagnostic_column` | Section B — `diagnostic` column recognised as diagnosis |
| `TestPADUFES20Loader.test_alternate_metadata_field_names_are_remapped` | Section C — `gender`/`region`/`history` remapped to canonical fields |

Plus existing label-mapping tests (`test_scc_is_excluded_not_merged`, `test_scc_kept_when_requested`, `test_build_mapping_resolves_all_seven_classes`, etc.) continue to cover Section D/E invariants.

---

## Section G — Test suite + validation report

**Test suite:** `tests/test_datasets.py`

```
25 passed in 3.46s
```

All 25 dataset tests pass (label mapping + all four loaders: HAM10000, ISIC 2018, ISIC 2019, PAD-UFES-20). No regressions.

**Validation report:** `reports/dataset_validation_report_20261129-140738.json`

Generated by `tools/generate_validation_report.py` (new tool). The filename is unique (timestamped) and does not overwrite any existing `reports/dataset_validation_report.json`.

Key report findings:

| Invariant | Value |
|-----------|-------|
| `all_loaders_available` | true |
| `scc_never_folded_into_akiec` | true |
| HAM10000 long | 7 samples, 7 native classes |
| ISIC 2018 long | 4 samples |
| ISIC 2018 one-hot | 7 samples, all 7 classes |
| PAD-UFES-20 diagnostic + canonical fields | 5 samples, metadata present, SCC excluded from unified |
| PAD-UFES-20 dx + alias fields | 5 samples, metadata present, SCC excluded from unified |
| Label mapping: SCC excluded, AKIEC index preserved, no unmapped | true |
| PAD aliases (ack/nev/sek) resolve correctly | true |

---

## Files changed

| File | Change type | Purpose |
|------|-------------|---------|
| `data/label_mapping.py` | Modified | Merged PAD-UFES-20 aliases into single `AKIEC`/`BKL`/`NV` entries (removed duplicate keys); SCC stays separate, never merged into AKIEC |
| `data/loaders/isic2018.py` | Modified | One-hot format detection + decoding; `ONE_HOT_CLASSES`, `_one_hot_columns`, `_rows_from_one_hot_format` |
| `data/loaders/pad_ufes20.py` | Modified | `diagnostic` in `label_columns`; `METADATA_FIELD_ALIASES`; `_normalize_metadata_columns` |
| `tests/test_datasets.py` | Modified | 3 regression tests (one-hot, diagnostic column, alternate metadata fields) |
| `tools/generate_validation_report.py` | New | Exercises all loaders on synthetic trees; writes unique-named JSON report |
| `reports/dataset_validation_report_20261129-140738.json` | New | Generated validation report (unique filename, no overwrite) |

---

## Standing constraints honored

- No training run locally (remote GTX 1070 only).
- No config or checkpoint changes.
- No test-set tuning; test split used once only.
- No label modification or sample removal; SCC retained in manifests, excluded only from the unified head.
- No 90–95% accuracy claims made.
- No commits/pushes made (working tree left with modifications + new files for user review).
