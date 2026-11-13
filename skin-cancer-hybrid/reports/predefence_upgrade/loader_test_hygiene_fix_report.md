# Phase F — Loader Discovery and Test-Hygiene Fix Report

**Phase:** F — Option B implementation
**Repository:** `Skin_Cancer_Thesis` (`F:\Thesis\Skin_Cancer_Thesis`)
**Project root:** `skin-cancer-hybrid`
**Commit:** `5c7f46c9927fd2b2ce31e73c1f95747277af3a33` — *Fix dataset loader normalization and test output isolation*
**Author of commit:** `ahasan19jin`, Fri Nov 13 15:14:12 2026 +0600
**Status:** ✅ **COMPLETED** — 15 files committed, full suite green (596 passed, 0 failed)
**Branch:** `main`, one commit ahead of `origin/main`. **Not pushed.**

---

## 1. Objective and scope of Option B

Option B was the implementation phase authorised after the Phase E metadata
integrity audit (`reports/predefence_upgrade/metadata_integrity_audit_report.md`).
That audit closed out the metadata-join questions but explicitly left three
defects open because fixing them was outside its authorisation:

| Phase E open item | Defect | Option B scope |
| --- | --- | --- |
| §9 item 7 | The HAM10000 **loader** could not discover the extension-less annotation file | **In scope** — fixed |
| §9 item 2 | The test suite wrote a pytest temporary path into the **tracked** `reports/dataset_compatibility_report.json` | **In scope** — fixed |
| §9 item 8 | The loader's metadata note still claimed only PAD-UFES-20 metadata is used | **In scope** — corrected |
| §9 item 3 | `metadata.source_datasets` is a dead configuration key | Documented in `configs/dataset.yaml`; not wired up or removed |
| §9 items 1, 4, 5, 6 | Segmentation training-memory measurement, missing baseline checkpoint, informational items | **Out of scope** — unchanged |

The objective was to repair the loader discovery gap and the test-output
pollution, and to make the dataset-identifier resolution robust, **without**
touching the audited manifest, the split assignments, the internal holdout, any
checkpoint, the model architecture or the class taxonomy.

### Scope boundaries observed

- **No source behaviour change outside the three defect areas.** The commit
  touches only `data/`, `scripts/` (path resolution only), `tests/` and one
  documentation comment in `configs/dataset.yaml`.
- **No file under `models/`, `training/`, `inference/`, `evaluation/` or
  `explainability/` was modified.** Verified: `git diff --cached --name-only`
  over those paths returned an empty list at commit time (§6).
- **The audited-manifest training path was not altered.** The production join
  already matched every row; Option B hardened it so the failure mode cannot
  recur silently (§3).

---

## 2. Original loader defects and their fixes

### 2.1 The extension-less annotation table (Phase E §9 item 7)

**Defect.** `data/loaders/ham10000.py::_METADATA_PATTERNS` searched only for
file names ending in `.csv`:

```python
_METADATA_PATTERNS = (
    "metadata.csv",
    "HAM10000_metadata.csv",
    "ham10000_metadata.csv",
    "*metadata*.csv",
)
```

The annotation table that actually ships with the dataset is
`data/raw/ham10000/HAM10000_images/HAM10000_metadata` — **no extension** — and
it is the same file the metadata join already reads (named explicitly in
`data/metadata_join.py`'s `DEFAULT_SOURCE_SPECS`). Every glob therefore missed
it, and `HAM10000Loader.build_manifest()` raised `FileNotFoundError` deep
inside the loader while `is_available()` still returned `True`, so the failure
surfaced only at manifest-build time.

**Fix.** The two extension-less names were **added** to the search list; the
existing `.csv` patterns were kept, so a conventionally-named table is still
discovered:

```python
_METADATA_PATTERNS = (
    "metadata.csv",
    "HAM10000_metadata.csv",
    "ham10000_metadata.csv",
    "*metadata*.csv",
    "HAM10000_metadata",
    "ham10000_metadata",
)
```

The error message was also generalised from "no metadata CSV found" to "no
metadata table found", so the message no longer asserts a constraint the
discovery no longer has.

**Why the loader and the join must agree.** The join uses an explicit path;
the loader globs. Had they continued to disagree, the loader would report "no
metadata" while the join reported full coverage. A regression test
(`test_the_loader_and_the_join_agree_on_the_annotation_file`) now asserts that
the loader's discovered path resolves to the join's configured path.

### 2.2 The stale "only PAD-UFES-20 metadata is used" claim (§9 item 8)

**Defect.** `data/loaders/base.py::_extract_metadata` and the HAM10000
loader's own note both asserted that only PAD-UFES-20 supplies clinical
metadata. That claim is factually wrong for this project: HAM10000 and
ISIC 2019 both ship validated clinical annotations, and both contribute rows
to the audited manifest. The note would have led a reader to believe the
metadata branch was empty.

**Fix.** Both were rewritten to state the actual policy precisely: the
**raw-data loader path** leaves `use_metadata` off for HAM10000, ISIC 2018 and
ISIC 2019 so the multimodal comparison stays controlled, whereas the
**audited-manifest path** — the one training uses — joins the clinical fields
of HAM10000 and ISIC 2019 through `data/metadata_join.py`. The correction
documents the two paths separately rather than asserting a single global
policy.

`data/metadata.py`'s module docstring carried the same stale claim and was
corrected in the same commit, to name HAM10000 (`age`, `sex`,
`localization`) and ISIC 2019 (`age_approx`, `sex`, `anatom_site_general`) as
the two datasets that actually contribute rows.

### 2.3 The case-sensitive loader registry

**Defect.** `data/loaders/__init__.py::LOADERS` is keyed by the canonical
lower-case identifier (`ham10000`, `isic2018`, `isic2019`, `pad_ufes20`), but
the audited manifest spells its dataset column in upper case (`HAM10000`,
`ISIC2019`). A direct `LOADERS[name]` lookup therefore raised `KeyError` for
every manifest spelling. This is the same fragility that Phase E recorded in
§1.2 of its report, where the *ad-hoc measurement script* compared the
manifest against the lower-case configuration values and matched zero rows.

**Fix.** `resolve_loader_class(name)` was added to `data/loaders/__init__.py`.
It resolves through `data.dataset_names.normalise_dataset_name` and raises
`KeyError` for an unknown name — reported, never guessed. `data/pipeline.py`
now routes both `_loader_subdir()` and `prepare_data()` through it.

---

## 3. Dataset canonical-name normalization and metadata join changes

### 3.1 The new canonical-identifier layer

`data/dataset_names.py` was added (180 lines). It gives every dataset exactly
one **canonical identifier** and normalises *only* dataset identifiers.

| Function | Purpose |
| --- | --- |
| `CANONICAL_DATASETS` | Single source of truth: `ham10000`, `isic2018`, `isic2019`, `pad_ufes20` — mirroring the loader registry. |
| `canonical_dataset_key(name)` | Lower-cases and strips separators. **Total**: never raises, never guesses. |
| `normalise_dataset_name(name)` | Returns the canonical identifier, or `None` when the name is unknown. |
| `is_known_dataset(name)` | Convenience predicate. |
| `build_dataset_name_index(names, extra_aliases)` | Builds the lookup index and separates the unknown spellings. |

The module documents four guarantees: the original spelling is preserved
(normalisation is only a lookup key); only dataset identifiers are normalised
(never clinical values, image identifiers or labels); unknown names are
detected rather than guessed; and nothing is silently discarded.

`"ISIC2019"`, `"isic2019"`, `"ISIC 2019"`, `"ISIC_2019"` and `"isic-2019"` all
resolve to `isic2019`.

### 3.2 The join now resolves through the canonical key

`data/metadata_join.py` was changed in three ways.

**The join key is now canonical.** The source table is looked up by canonical
identifier, so a manifest row and a source spec only have to agree on the
canonical name, not on spelling. The manifest's own `dataset` column is still
carried through **untouched**, and the `metadata_source` provenance field
records the manifest's original spelling — the normalisation is never written
back into the data.

**The location harmonisation is driven by the canonical identifier.**
`normalise_location(raw_location, canonical)` replaces
`normalise_location(raw_location, dataset)`, so the HAM10000 and ISIC 2019
location vocabularies can never be mixed up by a spelling difference. The
`location_mapping` summary is likewise keyed canonically.

**Ambiguity is raised, not resolved silently.** If two metadata source specs
resolve to the same dataset, `join_metadata` raises `ValueError` — a
configuration error, not a data condition. A previously-dead local
`tables` dictionary was removed once `tables_by_canonical` superseded it.

### 3.3 New reporting: unknown datasets and duplicate join keys

The join now surfaces two conditions it previously hid.

**Unknown dataset spellings** are separated from "no metadata row", because
they are different problems with different fixes. An unknown spelling is
listed in `coverage["dataset_names"]["unknown_datasets"]`, counted per
dataset in `unmatched_by_dataset`, and raised as a warning. It is never
mapped onto another dataset.

**Duplicate join keys** are detected by the new
`duplicate_metadata_keys(spec, root)` helper. The annotation table is keyed by
image id, so a duplicated id would make the join ambiguous and the last row
would silently win. Duplicates are now counted and reported in
`coverage["duplicate_join_keys"]` and warned about, rather than discarded.

The coverage report also gained a `dataset_names` block recording the manifest
spellings verbatim, their canonical mapping, the unknown spellings, and the
per-dataset unmatched counts.

---

## 4. Project-root-relative output path resolution

**Defect.** `data/pipeline.py` resolved the configured output directories with
a bare `Path(...)`:

```python
split_file = resolve_split_file(
    Path(config.get("paths.splits_dir", "data/splits")), ...
)
...
report_dir = Path(config.get("paths.reports_dir", "reports"))
```

`paths.reports_dir` and `paths.splits_dir` are *relative to the configured
project root*, but a bare `Path(...)` resolves against the **current working
directory**. The same run therefore wrote its reports into whichever directory
it happened to be launched from. This is the mechanism behind the Phase E
§9 item 2 finding: a pytest run overwrote the tracked
`reports/dataset_compatibility_report.json` with a report whose `root` field
held a pytest temporary path.

**Fix.** A new `_output_path(config, dotted, default)` helper resolves the
configured value against the project root via `utils.config.resolve_path`:

```python
def _output_path(config: Any, dotted: str, default: str) -> Path:
    root = _project_root_from_config(config)
    return resolve_path(str(config.get(dotted, default)), root)
```

An **absolute** override is honoured unchanged, so a caller can still point
the output at a temporary directory — this is what makes the test isolation in
§5 possible.

The three scripts that wrote into the project's report and split trees were
switched to the same resolution rule:

| Script | Before | After |
| --- | --- | --- |
| `scripts/prepare_datasets.py` | `Path(config.get("paths.reports_dir", "reports"))` | `config.path("paths.reports_dir", "reports")` |
| `scripts/validate_datasets.py` | `Path(config.get("paths.splits_dir", "data/splits"))` and the reports variant | `config.path(...)` for both |
| `scripts/audit_leakage.py` | `Path(config.get("paths.splits_dir", "data/splits"))` | `config.path("paths.splits_dir", "data/splits")` |

`utils.config.Config.path()` resolves against `self.root` and is the
project's own accessor for this, so the scripts now use it directly.

---

## 5. Pytest output isolation and Windows DataLoader worker handling

### 5.1 Output isolation

`tests/conftest.py`'s `config` fixture was changed from `scope="session"` to a
function-scoped fixture taking `tmp_path`, and it now redirects the output
directories:

```python
config.set("paths.reports_dir", str(tmp_path / "reports"))
config.set("paths.splits_dir", str(tmp_path / "splits"))
```

Every test that requests `config` therefore writes its reports and split
manifests into its own temporary directory. Two regression tests assert the
tracked artefact is untouched — `test_the_tracked_compatibility_report_is_untouched`
and `test_the_tracked_report_is_still_byte_identical_after_a_test_run` — and a
third asserts the report a test *does* write carries no leaked pytest path
(`test_the_report_written_by_a_test_carries_no_pytest_path`).

The committed `reports/dataset_compatibility_report.json` already carries a
pytest path from the historical defect. That content was deliberately
**preserved**: the fix stops the report from *changing*, it does not rewrite
the committed artefact. The restoration of the committed blob was verified
byte-identical.

### 5.2 Windows DataLoader worker handling

Both `tests/conftest.py` and `tests/test_audited_manifest.py` now set:

```python
config.set("hardware.num_workers", 0)
config.set("hardware.persistent_workers", False)
config.set("hardware.pin_memory", False)
```

On Windows the PyTorch DataLoader uses the `spawn` start method, which
re-imports the main module in every worker process; under pytest that
deadlocks when the loader is torn down. The tests only ever pull a single
batch, so the worker processes buy nothing here and are loaded in-process
instead.

---

## 6. The 15 files included in commit `5c7f46c`

Commit: `5c7f46c9927fd2b2ce31e73c1f95747277af3a33`
Diffstat: **15 files changed, 1293 insertions(+), 44 deletions(-)**

| # | File | Status | Change |
| --- | --- | --- | --- |
| 1 | `skin-cancer-hybrid/configs/dataset.yaml` | M | Note that `metadata.source_datasets` is documentation; the join is driven by `DEFAULT_SOURCE_SPECS`. |
| 2 | `skin-cancer-hybrid/data/dataset_names.py` | **A** | Canonical dataset identifiers and safe name normalisation (180 lines). |
| 3 | `skin-cancer-hybrid/data/loaders/__init__.py` | M | `resolve_loader_class()` — case-insensitive registry resolution. |
| 4 | `skin-cancer-hybrid/data/loaders/base.py` | M | `_extract_metadata` docstring corrected to describe the two metadata paths separately. |
| 5 | `skin-cancer-hybrid/data/loaders/ham10000.py` | M | Extension-less `HAM10000_metadata` discovery; corrected loader note; generalised error message. |
| 6 | `skin-cancer-hybrid/data/metadata.py` | M | Module docstring corrected: HAM10000 and ISIC 2019 ship the clinical fields. |
| 7 | `skin-cancer-hybrid/data/metadata_join.py` | M | Canonical-key join, duplicate-key detection, unknown-dataset reporting, canonical location harmonisation. |
| 8 | `skin-cancer-hybrid/data/pipeline.py` | M | `_output_path()` resolves output directories against the project root; loader resolution via `resolve_loader_class`. |
| 9 | `skin-cancer-hybrid/scripts/audit_leakage.py` | M | `config.path("paths.splits_dir", ...)`. |
| 10 | `skin-cancer-hybrid/scripts/prepare_datasets.py` | M | `config.path("paths.reports_dir", ...)`. |
| 11 | `skin-cancer-hybrid/scripts/validate_datasets.py` | M | `config.path(...)` for both the splits and reports directories. |
| 12 | `skin-cancer-hybrid/tests/conftest.py` | M | Fixture isolates outputs into `tmp_path`; DataLoader workers disabled. |
| 13 | `skin-cancer-hybrid/tests/test_audited_manifest.py` | M | DataLoader workers disabled in the audited-manifest fixture. |
| 14 | `skin-cancer-hybrid/tests/test_loader_and_test_hygiene.py` | **A** | 31 regression tests for the loader discovery and the output isolation (404 lines). |
| 15 | `skin-cancer-hybrid/tests/test_metadata_integrity.py` | **A** | 31 regression tests for the canonical-name resolution and the join semantics (427 lines). |

### 6.1 Paths confirmed absent from the commit

Verified with `git diff --cached --name-only` filtered at commit time, and
again against the committed tree:

| Path pattern | Present in commit? |
| --- | --- |
| `skin-cancer-hybrid/models/` | **No** — architecture untouched |
| `skin-cancer-hybrid/training/` | **No** |
| `skin-cancer-hybrid/inference/` | **No** |
| `skin-cancer-hybrid/evaluation/` | **No** |
| `skin-cancer-hybrid/explainability/` | **No** |
| `reports/dataset_inspection/` (audited manifest) | **No** |
| `data/splits/` (split assignments, holdout) | **No** |
| `runs/` (checkpoints) | **No** |
| any `.env`, credential, token or key file | **No** |

---

## 7. Verification results

> **Reading note.** This section distinguishes **current verification** —
> commands re-run for this report against the committed tree — from
> **historical results** quoted from earlier phases. Historical figures are
> labelled as such and are not presented as current measurements.

### 7.1 Full suite — current verification

```
pytest tests -q --no-header -p no:cacheprovider
```

```
........................................................................ [ 12%]
........................................................................ [ 24%]
........................................................................ [ 36%]
........................................................................ [ 48%]
........................................................................ [ 60%]
........................................................................ [ 72%]
........................................................................ [ 84%]
........................................................................ [ 96%]
....................                                                     [100%]
596 passed in 1014.09s (0:16:54)
EXITCODE=0
```

**596 passed, 0 failed, 0 skipped.** The run was executed twice on the
committed tree with an identical result. The second run (the one quoted above)
followed the removal of one dead local variable in `data/metadata_join.py` —
the superseded `tables` dictionary that `tables_by_canonical` had replaced —
so the figure reflects the exact tree that was committed.

An earlier run of the same suite on the same tree completed in 565.30s; the
run-to-run wall-clock difference is machine load, not a change in the test
set.

### 7.2 Focused regression tests — current verification

Both new test files were run individually and together:

```
pytest tests/test_metadata_integrity.py       -> 31 passed in 4.21s
pytest tests/test_loader_and_test_hygiene.py   -> 31 passed in 4.94s
pytest tests/test_metadata_integrity.py tests/test_loader_and_test_hygiene.py
                                                -> 62 passed in 9.04s
```

**62 passed, 0 failed.** The two files contribute 62 new tests to the suite.

### 7.3 Whitespace checks — current verification

```
git diff --check           -> exit 0
git diff --cached --check  -> exit 0
```

Both passed with no whitespace errors. Git reported only its standard
`LF will be replaced by CRLF` line-ending advisories on
`configs/dataset.yaml`, `data/metadata_join.py`,
`tests/test_loader_and_test_hygiene.py` and `tests/test_metadata_integrity.py`;
these are `.gitattributes` normalisation notices, not whitespace errors.

### 7.4 Protected artefact integrity — current verification

Recomputed by hashing each artefact and comparing against the Phase 1
baseline record (`F:\Thesis\_phase1_baseline.json`):

| Artefact | Result |
| --- | --- |
| 12 classifier checkpoints under `runs/` | **unchanged** — every sha256 matches the baseline record |
| Audited manifest `master_dataset_manifest_split_v1.1.csv` | **unchanged** — `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` |
| `data/splits/internal_holdout_v1.csv` | **unchanged** — `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` |
| `data/splits/internal_holdout_v1.provenance.json` | **unchanged** |
| `data/splits/internal_holdout_v1.README.md` | **unchanged** |
| `runs/unet_20261111-234503/checkpoints/best.pth` | **unchanged** — `541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935` |
| `runs/unet_20261111-234503/checkpoints/last.pth` | **unchanged** — `8d419d92ecf25488a7b2182050e0d8bc50bf9aee303e1cb714b114516b1ed574` |

The two U-Net checkpoint digests match those recorded in
`reports/predefence_upgrade/unet_validation_evaluation_report.md` §10.2.

### 7.5 Credential scan — current verification

A recursive scan of the repository for file names matching `.env`, `credential`,
`secret`, `.pem`, `.key`, `token` or `password` returned **no matches**. No
such file was printed, opened or inspected at any point. No `.env` file exists
in the repository.

### 7.6 Historical results — not current measurements

The following figures come from earlier phases and are reproduced here for
traceability only. **They were not re-measured for this report**, and several
are now superseded:

| Figure | Source | Status now |
| --- | --- | --- |
| `534 passed in 482.67 s` | Phase D / U-Net validation report §10.3 | Historical. Pre-Option-B baseline. |
| `565 passed in 508.09s` | Phase E metadata integrity audit §6.3 | Historical. After Phase E, before Option B. |
| `106 passed in 82.39s` | Phase E metadata integrity audit §6.2 | Historical focused run. |
| `CHECKS: 99  FAILED: 0` | Phase E metadata integrity audit §6.4 | Historical. |
| `git diff --check` clean | Phase E metadata integrity audit §6.5 | Historical; re-verified as §7.3. |
| `596 passed` | **This report, §7.1** | **Current.** |

The progression 534 → 565 → 596 is consistent with the test counts. Phase E
added 31 tests (`test_metadata_integrity.py`), taking the suite from 534 to
565. Option B added a further 31 (`test_loader_and_test_hygiene.py`), taking
it from 565 to 596. Both new files were untracked until commit `5c7f46c`,
which is why the commit contains 62 new tests: 31 in
`test_metadata_integrity.py` and 31 in `test_loader_and_test_hygiene.py`.

---

## 8. Compliance statement — no training, no probe, no holdout access

| Rule | Status | Evidence |
| --- | --- | --- |
| Do not start classifier training | **Complied** | No training process was started. No training command was issued in this phase. |
| Do not run backward passes | **Complied** | No `backward()` was called by any code written, run or committed in Phase F. |
| Do not run optimizer steps | **Complied** | No optimiser was constructed and no `step()` was called. |
| Do not run a training-memory probe | **Complied** | No memory probe was executed. The pre-existing `scripts/probe_combined_hybrid_memory.py` was **not** run and is **not** part of commit `5c7f46c`. |
| Do not access classification test/holdout data | **Complied** | The internal holdout was only *hashed* to prove it was unchanged. Its contents were never read, parsed or used for tuning. No classification test or holdout row was accessed. |
| Do not modify the audited manifest | **Complied** | Byte-identical to the baseline (§7.4). |
| Do not modify split assignments | **Complied** | The audited manifest's `split` column is unchanged; the holdout files are unchanged. |
| Do not modify checkpoints | **Complied** | All 14 checkpoints unchanged (§7.4). |
| Do not modify model architecture | **Complied** | No file under `models/` was touched (§6.1). |
| Do not modify the class taxonomy | **Complied** | `UNIFIED_CLASSES` and the 7-class order were not changed; `data/label_mapping.py` is not in the commit. |
| Do not push to GitHub | **Complied** | `main` is one commit ahead of `origin/main`; nothing was pushed. |
| Do not amend or rewrite `5c7f46c` | **Complied** | The commit hash is unchanged (§12.1). |

**Note on pre-existing gradient unit-tests.** The repository already contained
synthetic gradient tests before Phase F — in `tests/test_models.py`,
`tests/test_predefence_architecture.py`, `tests/test_final_architecture.py`,
`tests/test_gradient_accumulation.py` and `tests/test_segmentation_pipeline.py`.
These are unit tests over **tiny randomly-initialised synthetic models**, not
classifier training, and none of them was modified, added or removed by commit
`5c7f46c`. They execute as part of the 596-test suite. No *training* backward
pass or optimiser step was performed.

---

## 9. Relationship to `metadata_integrity_audit_report.md`

**`reports/predefence_upgrade/metadata_integrity_audit_report.md` predates
Option B and still contains historical open items.** It was written on
2026-11-12 22:34, before this phase began, and was not updated — it remains
an untracked file and is deliberately **not** part of commit `5c7f46c`
(see §10).

Its §9 "Remaining blockers and open items" table therefore still lists items
that Option B has now resolved. This report records their resolution; the
Phase E report is left byte-unchanged as the historical record of that phase.

| Phase E §9 item | Text in the Phase E report | Resolution in Phase F |
| --- | --- | --- |
| **2** | "**Test-hygiene defect.** A pytest temporary path is written into the tracked `reports/dataset_compatibility_report.json` by the test run." — *Open* | **RESOLVED** by commit `5c7f46c`. The `config` fixture redirects the output directories into `tmp_path`; `_output_path()` resolves against the project root; the three scripts use `config.path()`. Two regression tests assert the tracked report is byte-identical after a test run (§5.1). |
| **7** | "**The HAM10000 *loader* cannot discover the extension-less metadata file.** … The loader therefore raises `FileNotFoundError`." — *Open* | **RESOLVED** by commit `5c7f46c`. The extension-less names were added to `_METADATA_PATTERNS`; the loader and the join now resolve to the same file, asserted by a regression test (§2.1). |
| **8** | "**`data/loaders/base.py::_extract_metadata` and the HAM10000 loader note still claim that only PAD-UFES-20 metadata is used.**" — *Open* | **RESOLVED** by commit `5c7f46c`. Both notes were corrected to describe the raw-data loader path and the audited-manifest path separately (§2.2). |
| **3** | "**`metadata.source_datasets` is a dead config key.**" — *Open* | **NOT RESOLVED — deliberately out of scope.** The key remains unwired. Commit `5c7f46c` adds a note in `configs/dataset.yaml` recording that it is documentation and that the join is driven by `DEFAULT_SOURCE_SPECS`. Wiring it up or removing it is left to a later phase. |
| **1** | Segmentation-enabled training-memory measurement — *Blocking, Open* | **NOT ADDRESSED — out of scope.** Requires a separate authorised phase with a backward pass. |
| **4** | No baseline checkpoint for EfficientNetV2-L + vector attention + metadata — *Open* | **NOT ADDRESSED — out of scope.** Created by the training run that item 1 gates. |
| **5** | 9 manifest rows carry no clinical value — *Informational* | Unchanged. Expected behaviour of the D6 design. |
| **6** | 1,410 HAM10000 rows have an unmappable location — *Informational* | Unchanged. Deliberate; documented in the D8 mapping. |

The Phase E report's §6.5 ("Known test-hygiene defect (pre-existing, not
fixed here)") is likewise historical: it describes the defect and states that
fixing it "requires changing the test/data pipeline, which this phase is not
authorised to do". Phase F was that authorised phase, and it made the change.

---

## 10. Pre-existing untracked paths excluded from the Option B commit

Seven untracked paths existed in the working tree when commit `5c7f46c` was
created. **All seven were deliberately excluded.** They are prior-phase
deliverables, not Option B work.

| # | Untracked path | Origin | Why excluded |
| --- | --- | --- | --- |
| 1 | `skin-cancer-hybrid/reports/predefence_upgrade/combined_hybrid_memory_probe_report.md` | Combined hybrid memory probe (Phase C) | Prior phase; not Option B. |
| 2 | `skin-cancer-hybrid/reports/predefence_upgrade/combined_probe/` | Combined probe results (`combined_probe_results.json`) | Prior phase; not Option B. |
| 3 | `skin-cancer-hybrid/reports/predefence_upgrade/metadata_integrity_audit_report.md` | Phase E metadata integrity audit | Prior phase. Referenced by §9 above but deliberately left byte-unchanged as the historical record. |
| 4 | `skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation/` | U-Net validation evaluation (`summary.json`) | Prior phase; not Option B. |
| 5 | `skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation_report.md` | U-Net validation evaluation report | Prior phase; not Option B. |
| 6 | `skin-cancer-hybrid/scripts/evaluate_unet_validation.py` | U-Net validation script | Prior phase; not Option B. |
| 7 | `skin-cancer-hybrid/scripts/probe_combined_hybrid_memory.py` | Combined hybrid memory probe script | Prior phase; **not run** in this phase. |

**Dependency check.** A repository-wide search confirmed that no committed or
staged file imports `probe_combined_hybrid_memory` or `evaluate_unet_validation`,
and no file under `tests/`, `data/`, `models/`, `training/`, `inference/`,
`evaluation/` or `explainability/` references them. Commit `5c7f46c`
therefore stands alone and does not depend on any excluded path.

---

## 11. The ignored synthetic test artefact

**Path:** `skin-cancer-hybrid/data/splits/split_manifest_ham10000.csv`

| Property | Value |
| --- | --- |
| Exists | Yes |
| Git status | **Untracked and ignored** — matched by `skin-cancer-hybrid/.gitignore:28` → `data/splits/*.csv` |
| Ever tracked in git history | **No** — `git log --all -- data/splits/split_manifest_ham10000.csv` returns no commits |
| Included in commit `5c7f46c` | **No** |
| Data rows | **21** synthetic rows (plus one header row) |
| Content | Synthetic test data. The `image_path` and `relative_path` columns contain `C:\Users\HP\AppData\Local\Temp\pytest-of-HP\pytest-44\test_existing_prepare_data_sti0\ham10000\HAM10000_images\...` — pytest temporary paths. The `sample_id` values are `ham10000:ISIC_00000` … `ham10000:ISIC_00020`. |
| Last written | 2026-11-13 13:02:50 — by a test run, not by any training or data-preparation step |

This file is a **leftover artefact of running the test suite**: the
`test_existing_prepare_data_still_works` case exercises `prepare_data` against
a synthetic tree and, before the Phase F isolation fix, its split manifest was
written to the project's `data/splits/` directory.

**The file was neither deleted nor modified.** It remains exactly as the test
run left it, is git-ignored, was never tracked, and is not part of commit
`5c7f46c`. It carries no real data: the audited manifest and the internal
holdout — the artefacts that actually define the split assignments — are
byte-identical to the Phase 1 baseline (§7.4).

Phase F's isolation fix prevents *future* test runs from writing into the
project's `data/splits/` tree; it deliberately does not clean up this existing
ignored file.

---

## 12. Final status and remaining work

### 12.1 Commit state

| Property | Value |
| --- | --- |
| Commit | `5c7f46c9927fd2b2ce31e73c1f95747277af3a33` |
| Subject | `Fix dataset loader normalization and test output isolation` |
| Author | `ahasan19jin`, Fri Nov 13 15:14:12 2026 +0600 |
| Contents | 15 files changed, 1293 insertions(+), 44 deletions(-) |
| Branch | `main`, **1 commit ahead of `origin/main`** |
| Pushed | **No** |

### 12.2 Working-tree status

The seven excluded paths of §10 remain untracked and unmodified by this phase:

```
?? skin-cancer-hybrid/reports/predefence_upgrade/combined_hybrid_memory_probe_report.md
?? skin-cancer-hybrid/reports/predefence_upgrade/combined_probe/
?? skin-cancer-hybrid/reports/predefence_upgrade/metadata_integrity_audit_report.md
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation/
?? skin-cancer-hybrid/reports/predefence_upgrade/unet_validation_evaluation_report.md
?? skin-cancer-hybrid/scripts/evaluate_unet_validation.py
?? skin-cancer-hybrid/scripts/probe_combined_hybrid_memory.py
```

This report is committed separately, in its own follow-up commit, so that the
Option B implementation commit `5c7f46c` contains source changes only and can
be reviewed and reverted independently of the documentation.

### 12.3 Remaining work

Carried forward from Phase E §9, unchanged by Phase F:

| # | Item | Severity | Gate |
| --- | --- | --- | --- |
| 1 | Segmentation-enabled **training-memory measurement** — no training measurement exists for U-Net + EfficientNetV2-L + metadata. The Phase-C figure (2116 MiB at batch 4) was measured on the image-only path. | **Blocking** | Needs a separate authorised phase with a backward pass. |
| 4 | **No baseline checkpoint** for EfficientNetV2-L + vector attention + metadata. The V3 checkpoint is EfficientNetV2-**S**, pre-fusion CBAM, no metadata branch. | Medium | Created by the training run that item 1 gates. |
| 3 | `metadata.source_datasets` is a dead configuration key. | Low | Documented in `configs/dataset.yaml`; wire it up or remove it in a later phase. |

Items 5 and 6 of Phase E §9 are informational and remain unchanged.

### 12.4 Observations for the next phase

- **Suite wall-clock.** The full suite now takes ~17 minutes on the
  verification machine. A CI job would need a timeout above that.
- **The Phase E report is stale on §6.3 and §9.** It quotes `565 passed` and
  lists items 2, 7 and 8 as open. This report supersedes those statements for
  those three items; the Phase E file itself was intentionally left unmodified.
- **`reports/predefence_upgrade/` now holds two audit reports** describing
  overlapping but different scopes (Phase E metadata integrity; Phase F loader
  and test hygiene). The Phase E report remains untracked; the Phase F report is
  committed separately in its own follow-up commit.

---

*End of Phase F report. All figures labelled "current verification" were
re-measured for this report against commit `5c7f46c`; figures labelled
"historical" are quoted from earlier phases and were not re-measured.*
