"""Join clinical metadata onto the audited manifest (phase 1).

Why this module exists
======================
The audited manifest
(:file:`reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`)
carries the image path, the label and the split, but **no metadata column**.
The raw clinical annotations, however, *do* exist for both datasets that the
manifest is built from:

* HAM10000 ships ``age``, ``sex`` and ``localization``
  (:file:`data/raw/ham10000/HAM10000_images/HAM10000_metadata`),
* ISIC 2019 ships ``age_approx``, ``sex`` and ``anatom_site_general``
  (:file:`data/raw/isic2019/ISIC_2019_Training_Metadata.csv`).

This module joins those annotations onto the manifest **by ``image_id``**
and produces one metadata record per row, in the project schema.

Guarantees
==========
1. **The manifest is never modified.**  The join happens in memory and
   produces a *new* frame.  The audited CSV keeps its own digest.
2. **No row is added, removed or reordered.**  The joined frame has exactly
   the same rows, in the same order, with the same ``split`` values as the
   input.  :func:`join_metadata` asserts this.
3. **Nothing is invented.**  A field that the source does not record becomes
   the explicit ``<MISSING>`` token; it is never imputed here.
4. **The location fields are never silently merged** (decision D8).  The raw
   vocabularies are kept side by side and the harmonised field is produced
   by the separately validated rules in :mod:`data.location`.
5. **The source is recorded.**  Every record carries ``metadata_source`` so a
   downstream analysis can tell which dataset contributed which field.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.dataset_names import (
    build_dataset_name_index,
    normalise_dataset_name,
)
from data.location import (
    MISSING_TOKEN,
    normalise_location,
    summarise_mapping,
)
from data.metadata import REQUESTED_FIELDS

__all__ = [
    "MetadataSourceSpec",
    "MetadataJoinResult",
    "DEFAULT_SOURCE_SPECS",
    "load_metadata_table",
    "duplicate_metadata_keys",
    "join_metadata",
    "metadata_presence",
    "record_has_metadata",
]

#: ``csv.field_size_limit`` is platform dependent; some mirrors carry very
#: wide rows, so the limit is raised defensively.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


@dataclass(frozen=True)
class MetadataSourceSpec:
    """Describes where one dataset's clinical annotations live.

    Attributes
    ----------
    dataset:
        The dataset key as it appears in the manifest's ``dataset`` column.
    metadata_path:
        The CSV that holds the annotations, relative to the project root.
    id_column:
        The column that identifies an image within that CSV.
    age_column:
        The column holding the age, or ``None`` when the dataset has none.
    sex_column:
        The column holding the sex, or ``None`` when the dataset has none.
    location_column:
        The column holding the raw anatomical location, or ``None``.
    location_field:
        The project field name the raw location is stored under.
    """

    dataset: str
    metadata_path: str
    id_column: str
    age_column: str | None = None
    sex_column: str | None = None
    location_column: str | None = None
    location_field: str = "location_normalized"


#: The metadata sources for the two datasets present in the audited manifest.
DEFAULT_SOURCE_SPECS: tuple[MetadataSourceSpec, ...] = (
    MetadataSourceSpec(
        dataset="HAM10000",
        metadata_path="data/raw/ham10000/HAM10000_images/HAM10000_metadata",
        id_column="image_id",
        age_column="age",
        sex_column="sex",
        location_column="localization",
        location_field="location_ham",
    ),
    MetadataSourceSpec(
        dataset="ISIC2019",
        metadata_path="data/raw/isic2019/ISIC_2019_Training_Metadata.csv",
        id_column="image",
        age_column="age_approx",
        sex_column="sex",
        location_column="anatom_site_general",
        location_field="location_isic",
    ),
)


@dataclass
class MetadataJoinResult:
    """The outcome of joining clinical metadata onto a manifest."""

    frame: Any  # pandas.DataFrame
    records: list[dict[str, Any]] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV into a list of string-valued dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            {str(k).strip(): ("" if v is None else str(v).strip()) for k, v in row.items()}
            for row in reader
        ]


def load_metadata_table(
    spec: MetadataSourceSpec,
    root: Path,
) -> dict[str, dict[str, str]]:
    """Load one dataset's annotations, keyed by image id.

    Parameters
    ----------
    spec:
        Where the annotations live.
    root:
        The project root, used to resolve the relative path.

    Returns
    -------
    dict
        Maps the image id onto its raw annotation row.  An empty mapping is
        returned when the file does not exist, so a missing source degrades
        the coverage instead of breaking the pipeline.

    Notes
    -----
    A duplicated id would silently overwrite the earlier row, because a
    dict keeps the last value written.  Such a key is therefore reported
    through :func:`duplicate_metadata_keys` instead of being dropped
    quietly.
    """
    path = root / spec.metadata_path
    if not path.exists():
        return {}
    rows = _read_rows(path)
    table: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row.get(spec.id_column, "")
        if key:
            table[key] = row
    return table


def duplicate_metadata_keys(
    spec: MetadataSourceSpec,
    root: Path,
) -> dict[str, int]:
    """Return the duplicated join keys of one metadata source.

    A duplicated image id would make the join ambiguous: the annotation
    table is keyed by the id, so the last row would silently win.  The
    duplicate is *reported* here rather than discarded, and the audit can
    then state exactly how many rows are affected.

    Returns
    -------
    dict
        Maps each duplicated key onto the number of rows carrying it.  An
        empty mapping means the source has no duplicate join keys.
    """
    path = root / spec.metadata_path
    if not path.exists():
        return {}

    rows = _read_rows(path)
    counts: Counter = Counter(
        row.get(spec.id_column, "") for row in rows
    )
    return {
        key: count
        for key, count in counts.items()
        if key and count > 1
    }


def _clean_age(value: str) -> str:
    """Return a cleaned age string, or the missing token."""
    if not value:
        return MISSING_TOKEN
    try:
        number = float(value)
    except ValueError:
        return MISSING_TOKEN
    if number != number:  # NaN
        return MISSING_TOKEN
    if number < 0:
        return MISSING_TOKEN
    return str(int(number)) if number == int(number) else str(number)


def _clean_sex(value: str) -> str:
    """Normalise the sex vocabulary across the sources.

    Both sources use ``male``/``female``; HAM10000 additionally records
    ``unknown`` for 57 rows.  An unknown sex is treated as *missing* rather
    than as a third category, because "unknown" carries no clinical signal
    and would otherwise become a learnable shortcut.
    """
    if not value:
        return MISSING_TOKEN
    lowered = value.strip().lower()
    if lowered in {"male", "m"}:
        return "male"
    if lowered in {"female", "f"}:
        return "female"
    return MISSING_TOKEN


def join_metadata(
    manifest: Any,
    root: Path,
    specs: Sequence[MetadataSourceSpec] = DEFAULT_SOURCE_SPECS,
) -> MetadataJoinResult:
    """Join clinical metadata onto a manifest frame.

    Parameters
    ----------
    manifest:
        The audited manifest as a pandas DataFrame.  It is **not** modified.
    root:
        The project root, used to resolve the metadata paths.
    specs:
        Where each dataset's annotations live.

    Returns
    -------
    MetadataJoinResult
        The joined frame, one metadata record per manifest row, a coverage
        summary and any warnings.
    """
    import pandas as pd

    frame = manifest.copy()

    required = {"dataset", "split"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "The manifest is missing the columns "
            f"{sorted(missing_columns)}; the metadata join needs at least "
            "dataset and split."
        )

    # The image identifier column differs between the raw audited manifest
    # (``image_id``) and the adapted manifest schema (``original_id``).  Both
    # are accepted; the join is keyed on whichever is present.
    id_column = None
    for candidate in ("image_id", "original_id", "sample_id"):
        if candidate in frame.columns:
            id_column = candidate
            break
    if id_column is None:
        raise ValueError(
            "The manifest carries no image identifier column; the metadata "
            "join needs one of image_id, original_id or sample_id."
        )

    original_rows = len(frame)
    original_splits = frame["split"].astype(str).tolist()
    original_ids = frame[id_column].astype(str).tolist()

    records: list[dict[str, Any]] = []
    coverage_counts: Counter = Counter()
    per_dataset: dict[str, Counter] = {}
    raw_location_records: dict[str, list[dict[str, Any]]] = {}

    # -- the dataset-name index --------------------------------------------
    # The manifest, the loader registry and the configuration do not all
    # spell a dataset the same way.  The join therefore resolves the
    # *identifier* through a normalised lookup, while the manifest's own
    # ``dataset`` column is carried through untouched.
    #
    # A spelling that resolves to no known dataset is reported, never
    # guessed: it can never be silently mapped onto another dataset.
    manifest_spellings = frame["dataset"].astype(str).tolist()
    spec_spellings = [spec.dataset for spec in specs]

    resolution = build_dataset_name_index(
        [*manifest_spellings, *spec_spellings]
    )
    unknown_datasets = list(resolution.unknown)

    # -- the duplicate join keys of every source --------------------------
    # They are counted here so that the coverage report can state whether
    # the join key is unique, instead of the reader having to trust it.
    duplicate_keys: dict[str, dict[str, int]] = {}
    for spec in specs:
        duplicates = duplicate_metadata_keys(spec, root)
        if duplicates:
            duplicate_keys[spec.dataset] = duplicates

    # The source table is looked up by the *canonical* key, so a manifest
    # row and a source spec only have to agree on the canonical identifier.
    tables_by_canonical: dict[str, dict[str, dict[str, str]]] = {}
    spec_by_canonical: dict[str, MetadataSourceSpec] = {}
    for spec in specs:
        canonical = normalise_dataset_name(spec.dataset)
        if canonical is None:
            # A spec whose dataset is unknown to the registry cannot be
            # matched at all; it is reported through ``unknown_datasets``.
            continue
        if canonical in spec_by_canonical:
            # Two specs that resolve to the same dataset would make the
            # lookup ambiguous.  This is a configuration error, not a data
            # condition, so it is raised rather than silently resolved.
            raise ValueError(
                f"Two metadata source specs resolve to the same dataset "
                f"({canonical!r}): {spec_by_canonical[canonical].dataset!r} and "
                f"{spec.dataset!r}.  The join key would be ambiguous."
            )
        spec_by_canonical[canonical] = spec
        tables_by_canonical[canonical] = load_metadata_table(spec, root)

    # ``itertuples`` renames columns that are not valid Python identifiers,
    # so the rows are read through ``iterrows`` instead.
    unmatched_dataset_counts: Counter = Counter()
    for _, row in frame.iterrows():
        dataset = str(row.get("dataset", ""))
        image_id = str(row.get(id_column, ""))

        canonical = normalise_dataset_name(dataset)
        spec = spec_by_canonical.get(canonical) if canonical else None
        table = tables_by_canonical.get(canonical, {}) if canonical else {}
        raw = table.get(image_id) if spec is not None else None

        record: dict[str, Any] = {}

        if raw is None:
            record["age"] = MISSING_TOKEN
            record["sex"] = MISSING_TOKEN
            record["location_ham"] = MISSING_TOKEN
            record["location_isic"] = MISSING_TOKEN
            record["location_normalized"] = MISSING_TOKEN
            record["metadata_source"] = "<NONE>"
            coverage_counts["no_source_row"] += 1
            unmatched_dataset_counts[dataset] += 1
        else:
            record["age"] = _clean_age(raw.get(spec.age_column or "", ""))
            record["sex"] = _clean_sex(raw.get(spec.sex_column or "", ""))

            raw_location = raw.get(spec.location_column or "", "")
            record["location_ham"] = (
                raw_location.strip().lower()
                if spec.location_field == "location_ham" and raw_location
                else MISSING_TOKEN
            )
            record["location_isic"] = (
                raw_location.strip().lower()
                if spec.location_field == "location_isic" and raw_location
                else MISSING_TOKEN
            )

            # The location harmonisation is driven by the *canonical*
            # dataset identifier, so the two source vocabularies are never
            # mixed up by a spelling difference.
            if raw_location:
                normalised = normalise_location(raw_location, canonical)
            else:
                normalised = MISSING_TOKEN
            record["location_normalized"] = normalised
            # The provenance records the manifest's own spelling, so the
            # original value is never lost.
            record["metadata_source"] = dataset

            coverage_counts["matched"] += 1
            per_dataset.setdefault(dataset, Counter())["matched"] += 1
            raw_location_records.setdefault(canonical, []).append(
                {spec.location_column or "location": raw_location}
            )

            if record["age"] != MISSING_TOKEN:
                coverage_counts["age"] += 1
                per_dataset.setdefault(dataset, Counter())["age"] += 1
            if record["sex"] != MISSING_TOKEN:
                coverage_counts["sex"] += 1
                per_dataset.setdefault(dataset, Counter())["sex"] += 1
            if normalised not in {MISSING_TOKEN, "<UNMAPPED>"}:
                coverage_counts["location_normalized"] += 1
                per_dataset.setdefault(dataset, Counter())["location_normalized"] += 1

        records.append(record)

    # -- the join must not change the manifest ----------------------------
    joined = pd.DataFrame(records, index=frame.index)
    for column in joined.columns:
        frame[column] = joined[column]

    if len(frame) != original_rows:
        raise AssertionError(
            f"The metadata join changed the row count: {original_rows} -> {len(frame)}"
        )
    if frame["split"].astype(str).tolist() != original_splits:
        raise AssertionError("The metadata join changed the split assignment.")
    if frame[id_column].astype(str).tolist() != original_ids:
        raise AssertionError("The metadata join changed the image order.")

    # -- coverage summary --------------------------------------------------
    total = len(frame)
    coverage: dict[str, Any] = {
        "total_rows": total,
        "matched_to_a_source_row": coverage_counts["matched"],
        "no_source_row": coverage_counts["no_source_row"],
        "age_present": coverage_counts["age"],
        "sex_present": coverage_counts["sex"],
        "location_normalized_usable": coverage_counts["location_normalized"],
        "per_dataset": {
            name: dict(counts) for name, counts in per_dataset.items()
        },
        # -- the dataset-name resolution ----------------------------------
        # The manifest's own spellings are reported verbatim, together with
        # the canonical identifier they resolve to.  An unknown spelling is
        # listed separately and is never mapped onto another dataset.
        "dataset_names": {
            "manifest_spellings": sorted(set(manifest_spellings)),
            "canonical": {
                spelling: canonical
                for spelling, canonical in sorted(resolution.canonical.items())
            },
            "unknown_datasets": unknown_datasets,
            "unmatched_by_dataset": dict(unmatched_dataset_counts),
        },
        # -- the duplicate join keys ---------------------------------------
        # A duplicated id would make the join ambiguous, because the
        # annotation table is keyed by the id and the last row would win.
        "duplicate_join_keys": duplicate_keys,
    }

    # -- the six requested fields -------------------------------------------
    # The thesis requests six clinical fields.  Three of them are recorded by
    # the datasets in the manifest; three are not recorded by *any* dataset
    # in the manifest.  The unavailable ones are reported here with zero
    # coverage and an explicit reason, so the run summary states the
    # limitation instead of hiding it.  They are never imputed.
    requested_fields: dict[str, Any] = {}
    for spec in REQUESTED_FIELDS:
        if spec.name == "age":
            present = coverage_counts["age"]
        elif spec.name == "sex":
            present = coverage_counts["sex"]
        elif spec.name == "location":
            present = coverage_counts["location_normalized"]
        else:
            present = 0

        requested_fields[spec.name] = {
            "kind": spec.kind,
            "available": spec.available,
            "present_rows": present,
            "coverage_fraction": (present / total) if total else 0.0,
            "sources": list(spec.sources),
            "reason": spec.reason,
        }

    coverage["requested_fields"] = requested_fields

    warnings: list[str] = []

    if coverage_counts["no_source_row"]:
        warnings.append(
            f"{coverage_counts['no_source_row']} manifest row(s) have no "
            "matching clinical annotation row."
        )

    # -- the unknown dataset spellings -------------------------------------
    # A dataset name that resolves to no known dataset can never be joined.
    # It is reported explicitly, because "no metadata row" and "unknown
    # dataset" are different problems with different fixes.
    if unknown_datasets:
        warnings.append(
            f"{len(unknown_datasets)} unknown dataset name(s) in the manifest "
            f"or in the source specs: {unknown_datasets}.  They resolve to no "
            "known dataset and were not joined."
        )

    # -- the duplicate join keys -------------------------------------------
    if duplicate_keys:
        for dataset, duplicates in sorted(duplicate_keys.items()):
            warnings.append(
                f"{dataset} metadata source has {len(duplicates)} duplicated "
                f"image id(s) covering {sum(duplicates.values())} row(s).  The "
                "join key is not unique for those ids."
            )

    # -- the location mapping summary --------------------------------------
    # The three requested fields that no dataset in the manifest records are
    for spec in REQUESTED_FIELDS:
        if not spec.available:
            warnings.append(
                f"requested metadata field '{spec.name}' is unavailable: "
                f"{spec.reason}"
            )
    location_summaries: dict[str, Any] = {}
    for spec in specs:
        canonical = normalise_dataset_name(spec.dataset)
        if canonical is None:
            continue
        rows = raw_location_records.get(canonical)
        if not rows:
            continue
        location_summaries[spec.dataset] = summarise_mapping(
            rows, canonical, spec.location_column or ""
        )
    coverage["location_mapping"] = location_summaries

    return MetadataJoinResult(
        frame=frame,
        records=records,
        coverage=coverage,
        warnings=warnings,
    )


def record_has_metadata(record: Mapping[str, Any] | None) -> bool:
    """Return whether a single metadata record carries real clinical data.

    A record counts as *present* when it carries at least one real clinical
    value - an age, a sex or a usable location.  A record in which every
    field is the ``<MISSING>`` token does **not** count as present.

    This function exists because the presence flag cannot be inferred from the
    encoded vector: the encoder's "no metadata" vector is not all-zero (it
    contains the missing/one-hot indicators), so an ``abs().sum() > 0`` test
    would wrongly report that a metadata-less sample *has* metadata and would
    suppress the learned missing-metadata embedding.
    """
    if not record:
        return False
    return any(
        str(record.get(field, "")).strip() not in {"", MISSING_TOKEN}
        for field in ("age", "sex", "location_normalized")
    )


def metadata_presence(records: Iterable[Mapping[str, Any]]) -> list[bool]:
    """Return the explicit presence flag for each metadata record.

    See :func:`record_has_metadata` for why the flag cannot be derived from
    the encoded vector.
    """
    return [record_has_metadata(record) for record in records]
