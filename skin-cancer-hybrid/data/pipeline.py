"""End-to-end data pipeline shared by every training script.

:func:`prepare_data` performs the whole preparation chain exactly once:

1. discover the datasets that are present on disk,
2. build the harmonised manifest,
3. detect duplicates and near-duplicates,
4. create the leakage-safe train/val/test split,
5. fit the metadata encoder **on the training split only**,
6. compute the class weights **from the training split only**,
7. build the PyTorch datasets and DataLoaders.

Steps 5 and 6 are the two places where leakage would most easily creep in, so
they are implemented here once and used everywhere.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.augmentation import AugmentationConfig
from data.dataset_harmonization import (
    DatasetCompatibility,
    HarmonisationResult,
    build_compatibility_report,
    harmonise_manifests,
    write_compatibility_report,
)
from data.dataset_names import normalise_dataset_name
from data.deduplication import DedupConfig, DedupResult, find_duplicates
from data.label_mapping import UNIFIED_CLASSES, UNIFIED_PLUS_SCC_CLASSES
from data.loaders import LOADERS, DatasetManifest, resolve_loader_class
from data.loaders.base import ManifestSchema
from data.metadata import MetadataConfig, MetadataEncoder
from data.metadata_join import join_metadata, metadata_presence
from data.preprocessing import PreprocessConfig
from data.splitting import SplitConfig, SplitResult, make_splits, resolve_split_file
from utils.config import resolve_path
from utils.seeding import get_generator, seed_worker

__all__ = [
    "PreparedData",
    "prepare_data",
    "prepare_data_from_audited_manifest",
    "prepare_data_from_v3_manifest",
    "prepare_data_from_pad_audited_split",
    "build_dataloaders",
    "dataset_roots_from_config",
    "AUDITED_MANIFEST_COLUMNS",
    "AUDITED_MANIFEST_DATASETS",
    "AUDITED_SPLIT_NAMES",
    "V3_MANIFEST_COLUMNS",
]


@dataclass
class PreparedData:
    """Everything the training scripts need to start an experiment."""

    manifest: pd.DataFrame
    split_result: SplitResult
    harmonisation: HarmonisationResult
    dedup: DedupResult | None
    class_names: list[str]
    metadata_encoder: MetadataEncoder | None
    class_weights: torch.Tensor | None
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    split_path: Path | None = None
    compatibility_report_path: tuple[Path, Path] | None = None

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def summary(self) -> dict[str, Any]:
        return {
            "total_samples": int(len(self.manifest)),
            "train_samples": int(len(self.train_frame)),
            "val_samples": int(len(self.val_frame)),
            "test_samples": int(len(self.test_frame)),
            "class_names": list(self.class_names),
            "num_classes": self.num_classes,
            "metadata_dim": self.metadata_encoder.output_dim if self.metadata_encoder else 0,
            "warnings": list(self.warnings),
        }


def _output_path(config: Any, dotted: str, default: str) -> Path:
    """Resolve an output directory against the configured project root.

    The configured output paths (``paths.reports_dir``, ``paths.splits_dir``,
    ...) are *relative to the project root*.  Resolving them with a bare
    ``Path(...)`` would make them relative to the **current working
    directory** instead, so the same run would write its reports into
    whichever directory it happened to be started from.  That is what made
    the test suite overwrite the tracked
    ``reports/dataset_compatibility_report.json`` with a pytest temporary
    path.

    An absolute override is honoured unchanged, so a caller can still point
    the output at a temporary directory.
    """
    root = _project_root_from_config(config)
    return resolve_path(str(config.get(dotted, default)), root)


def dataset_roots_from_config(
    config: Any,
    raw_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve the expected root directory of each dataset.

    The root of a dataset is ``<raw_dir>/<dataset_name>`` unless the
    configuration overrides it explicitly.  Every path is configurable and no
    absolute path is hardcoded.
    """
    raw_root = Path(raw_dir) if raw_dir else Path(config.get("paths.raw_dir", "data/raw"))
    roots: dict[str, Path] = {}
    for name in LOADERS:
        override = config.get(f"datasets.roots.{name}", None)
        roots[name] = Path(override) if override else raw_root / name
    return roots


def _loader_subdir(name: str) -> str:
    loader_class = resolve_loader_class(name)
    return loader_class.default_subdir


def prepare_data(
    config: Any,
    datasets: Sequence[str] | None = None,
    raw_dir: str | Path | None = None,
    include_scc: bool = False,
    split_path: str | Path | None = None,
    reuse_split: bool = True,
    write_reports: bool = True,
) -> PreparedData:
    """Build the complete data pipeline.

    Parameters
    ----------
    config:
        The project configuration.
    datasets:
        Which datasets to include.  Defaults to the enabled ones.
    raw_dir:
        Override for the raw data directory.
    include_scc:
        Whether to use the 8-class label space (ISIC 2019 and PAD-UFES-20
        contain SCC; HAM10000 and ISIC 2018 do not).
    split_path:
        Where the split manifest is written / read from.
    reuse_split:
        Whether to reuse an existing split file.  Reusing the same split is
        essential for a fair ablation comparison.
    write_reports:
        Whether to write the compatibility report.

    Returns
    -------
    PreparedData
    """
    warnings: list[str] = []
    roots = dataset_roots_from_config(config, raw_dir)

    if datasets is None:
        enabled = config.get("datasets.enabled", {}) or {}
        datasets = [
            name for name in LOADERS if enabled.get(name, True)
        ]

    target_classes = (
        UNIFIED_PLUS_SCC_CLASSES if include_scc else UNIFIED_CLASSES
    )

    # -- 1. discover and load --------------------------------------------
    manifests: list[DatasetManifest] = []
    for name in datasets:
        # The dataset name is resolved through the canonical identifier, so
        # the manifest's upper-case spelling and the registry's lower-case
        # spelling select the same loader.
        canonical = normalise_dataset_name(name)
        if canonical is None:
            warnings.append(
                f"{name}: unknown dataset name - skipped."
            )
            continue
        root = roots.get(canonical, Path("data/raw") / canonical)
        loader = resolve_loader_class(canonical)(
            root=root, include_scc=include_scc
        )
        if not loader.is_available():
            warnings.append(
                f"{name}: dataset not found at {root} - skipped. "
                "See DATASET_GUIDE.md for the expected layout."
            )
            continue
        try:
            manifest = loader.build_manifest()
            manifests.append(manifest)
            warnings.append(
                f"{name}: {len(manifest)} samples loaded from {root}"
            )
        except Exception as exc:  # pragma: no cover - depends on real data
            warnings.append(f"{name}: failed to load ({exc}) - skipped.")

    if not manifests:
        raise RuntimeError(
            "No dataset could be loaded. Place at least one dataset under "
            f"{config.get('paths.raw_dir', 'data/raw')} and run "
            "scripts/prepare_datasets.py first.\n" + "\n".join(warnings)
        )

    # -- 2. harmonise ------------------------------------------------------
    harmonisation = harmonise_manifests(manifests, target_classes=target_classes)
    manifest_frame = harmonisation.frame
    warnings.extend(harmonisation.warnings)

    # -- 3. deduplicate ----------------------------------------------------
    dedup_result: DedupResult | None = None
    dedup_config = DedupConfig.from_config(config)
    if dedup_config.enabled and len(manifest_frame):
        dedup_result = find_duplicates(manifest_frame, dedup_config)
        manifest_frame = dedup_result.frame
        if dedup_result.num_exact_duplicates or dedup_result.num_near_duplicates:
            warnings.append(
                f"duplicates detected: {dedup_result.num_exact_duplicates} exact, "
                f"{dedup_result.num_near_duplicates} near-duplicate, "
                f"{dedup_result.num_cross_dataset} cross-dataset. "
                "Duplicates are grouped so they stay in the same split."
            )

    # -- 4. split ----------------------------------------------------------
    split_config = SplitConfig.from_config(config)
    active_datasets = sorted(manifest_frame["dataset"].unique())
    split_file = resolve_split_file(
        _output_path(config, "paths.splits_dir", "data/splits"),
        active_datasets,
        explicit=split_path,
    )

    if reuse_split and split_file.exists():
        existing = pd.read_csv(split_file, keep_default_na=False, dtype=str)
        if "sample_id" in existing.columns and "split" in existing.columns:
            mapping = dict(zip(existing["sample_id"], existing["split"]))
            manifest_frame["split"] = [
                mapping.get(str(sid), "") for sid in manifest_frame["sample_id"]
            ]
            missing = (manifest_frame["split"] == "").sum()
            if missing:
                # A stale split file must never silently move new samples into
                # the training split: that would leave validation and test
                # empty and make the reported metrics meaningless.  When a
                # significant part of the manifest is unknown to the split
                # file, the split is recomputed instead.
                coverage = len(manifest_frame) - missing
                coverage_ratio = coverage / max(len(manifest_frame), 1)
                if coverage_ratio < 0.5:
                    warnings.append(
                        f"The existing split file {split_file} only covers "
                        f"{coverage}/{len(manifest_frame)} samples "
                        f"({coverage_ratio:.1%}). The split is recomputed so "
                        "that validation and test sets are not left empty."
                    )
                    split_result = make_splits(manifest_frame, split_config)
                    manifest_frame = split_result.frame
                else:
                    warnings.append(
                        f"{missing} sample(s) are not present in the existing "
                        "split file and are assigned to the train split."
                    )
                    manifest_frame.loc[
                        manifest_frame["split"] == "", "split"
                    ] = "train"
                    split_result = SplitResult(frame=manifest_frame)
            else:
                split_result = SplitResult(frame=manifest_frame)
            split_result.warnings.append(
                f"Reused the existing split file {split_file}."
            )
        else:
            split_result = make_splits(manifest_frame, split_config)
    else:
        split_result = make_splits(manifest_frame, split_config)

    manifest_frame = split_result.frame
    warnings.extend(split_result.warnings)

    split_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_frame.to_csv(split_file, index=False)

    # -- 4b. exclude samples outside the active label space ----------------
    # A sample whose native label has no counterpart in the active head (for
    # example SCC when the 7-class space is used) keeps ``class_index = -1``.
    # Such rows must never reach the loss, because a negative target makes
    # CrossEntropy / FocalLoss raise "index -1 is out of bounds".
    #
    # The exclusion happens *after* splitting, so the split covers every
    # sample, and only the training frames are filtered: the manifest keeps
    # every row (nothing is silently discarded) and the excluded samples stay
    # visible in the manifest and in the compatibility report.
    if "unified_label_valid" in manifest_frame.columns:
        valid_mask = (
            manifest_frame["unified_label_valid"]
            .astype(str)
            .str.lower()
            .isin({"true", "1"})
        )
    else:
        valid_mask = pd.Series(True, index=manifest_frame.index)

    if "class_index" in manifest_frame.columns:
        index_values = pd.to_numeric(
            manifest_frame["class_index"], errors="coerce"
        ).fillna(-1).astype(int)
        valid_mask = valid_mask & (index_values >= 0)

    excluded = manifest_frame[~valid_mask]
    if len(excluded):
        by_class = excluded["native_label"].value_counts().to_dict()
        warnings.append(
            f"{len(excluded)} sample(s) excluded from the active label space "
            f"(not remapped, retained in the manifest): {by_class}. "
            "They are reported in the compatibility report and can be trained "
            "by enabling the 8-class space (--include-scc)."
        )

    # -- 5. metadata encoder (train split only) ----------------------------
    metadata_config = MetadataConfig.from_config(config)
    metadata_encoder: MetadataEncoder | None = None

    train_frame = manifest_frame[
        (manifest_frame["split"] == "train") & valid_mask
    ].copy()
    val_frame = manifest_frame[
        (manifest_frame["split"] == "val") & valid_mask
    ].copy()
    test_frame = manifest_frame[
        (manifest_frame["split"] == "test") & valid_mask
    ].copy()

    has_metadata_column = "metadata" in manifest_frame.columns
    any_metadata = False
    if has_metadata_column and len(train_frame):
        for raw in train_frame["metadata"]:
            if raw and str(raw).strip() not in {"", "nan", "{}", "None"}:
                any_metadata = True
                break

    if any_metadata:
        metadata_encoder = MetadataEncoder(metadata_config)
        records = _extract_metadata_records(train_frame)
        metadata_encoder.fit(records)
        warnings.append(
            f"metadata encoder fitted on the training split only "
            f"({len(records)} records, output_dim={metadata_encoder.output_dim})"
        )
    else:
        warnings.append(
            "No clinical metadata found in the training split - the metadata "
            "branch is disabled. Only PAD-UFES-20 provides metadata."
        )

    # -- 6. class weights (train split only) ------------------------------
    weighting = config.get("training.class_weighting", {}) or {}
    strategy = str(weighting.get("strategy", "effective_number"))
    beta = float(weighting.get("beta", 0.999))
    cap = float(weighting.get("cap", 10.0))
    normalize = bool(weighting.get("normalize_weights", True))

    class_names = list(harmonisation.class_list)
    train_labels = [
        int(value)
        for value in train_frame["class_index"].tolist()
        if str(value) not in {"", "nan", "None"} and int(value) >= 0
    ]
    class_weights = None
    if class_names and train_labels:
        from models.losses import compute_class_weights

        class_weights = compute_class_weights(
            train_labels,
            num_classes=len(class_names),
            strategy=strategy,
            beta=beta,
            cap=cap,
            normalize=normalize,
        )

    # -- 7. reports --------------------------------------------------------
    compatibility_report = None
    if write_reports:
        report = build_compatibility_report(harmonisation, include_scc=include_scc)
        report_dir = _output_path(config, "paths.reports_dir", "reports")
        compatibility_report = write_compatibility_report(report, report_dir)

    return PreparedData(
        manifest=manifest_frame,
        split_result=split_result,
        harmonisation=harmonisation,
        dedup=dedup_result,
        class_names=class_names,
        metadata_encoder=metadata_encoder,
        class_weights=class_weights,
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        warnings=warnings,
        split_path=split_file,
        compatibility_report_path=compatibility_report,
    )

#: Columns that the V3 master manifest must provide.
V3_MANIFEST_COLUMNS: list[str] = [
    "image_path",
    "dataset",
    "image_id",
    "canonical_label",
    "sha256",
    "split_group_id",
    "effective_split_group_id",
    "training_eligible",
    "review_status",
    "split",
]

#: The datasets the V3 manifest is allowed to contain.
V3_MANIFEST_DATASETS: tuple[str, ...] = ("HAM10000", "ISIC2018", "ISIC2019", "PAD_UFES_20")

# ---------------------------------------------------------------------------
# Audited master manifest (pre-split, leakage-safe)
# ---------------------------------------------------------------------------

#: Columns that the audited master manifest must provide.
AUDITED_MANIFEST_COLUMNS: list[str] = [
    "image_path",
    "dataset",
    "image_id",
    "lesion_id",
    "patient_id",
    "native_label",
    "canonical_label",
    "phash_group",
    "split_group_id",
    "split_eligible",
    "label_status",
    "sha256",
    "split",
]

#: The only datasets the audited manifest is allowed to contain.
AUDITED_MANIFEST_DATASETS: tuple[str, ...] = ("HAM10000", "ISIC2019", "PAD_UFES_20")

#: Split names used by the audited manifest.
AUDITED_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")

#: Audited split name -> internal split name used by the training code.
_AUDITED_SPLIT_TO_INTERNAL: dict[str, str] = {
    "train": "train",
    "validation": "val",
    "test": "test",
}

#: Real PAD audited artifact column names -> canonical pipeline column names.
#: Real audited PAD-UFES-20 manifests may ship ``img_id``/``effective_split_group_id``/
#: ``lesion_key`` instead of ``image_id``/``split_group_id``/``lesion_id`` and may omit
#: ``dataset``/``native_label``.  These are normalised before the shared contract
#: validator runs so the rest of the pipeline can consume the frame unchanged.
_PAD_COLUMN_REMAP: dict[str, str] = {
    "img_id": "image_id",
    "effective_split_group_id": "split_group_id",
    "lesion_key": "lesion_id",
}


def _normalise_pad_audited_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise real PAD audited artifact columns to canonical pipeline names.

    Returns a copy with ``img_id``/``effective_split_group_id``/``lesion_key`` renamed
    to ``image_id``/``split_group_id``/``lesion_id`` (when present and the canonical
    name is not already in use).  Missing ``dataset`` and ``native_label`` columns are
    filled with safe defaults so the shared audited-manifest contract can be validated.
    """
    frame = frame.copy()
    present = set(frame.columns)
    for source, target in _PAD_COLUMN_REMAP.items():
        if source in present and target not in present:
            frame = frame.rename(columns={source: target})
    if "dataset" not in frame.columns:
        frame["dataset"] = "PAD_UFES_20"
    if "native_label" not in frame.columns and "canonical_label" in frame.columns:
        frame["native_label"] = frame["canonical_label"]
    if "phash_group" not in frame.columns:
        fallback = frame["lesion_id"] if "lesion_id" in frame.columns else frame["image_id"]
        frame["phash_group"] = fallback.astype(str)
    if "split_eligible" not in frame.columns:
        frame["split_eligible"] = "True"
    if "label_status" not in frame.columns:
        frame["label_status"] = "VALIDATED"
    return frame


class AuditedManifestError(ValueError):
    """Raised when the audited manifest violates its documented contract."""


def _project_root_from_config(config: Any) -> Path:
    """Best-effort project root for resolving manifest-relative image paths."""
    root = getattr(config, "root", None)
    if root is None and isinstance(config, Mapping):
        root = config.get("project.root")
    return Path(root) if root else Path.cwd()


def _resolve_manifest_path(raw_path: str, root: Path) -> Path:
    """Resolve a manifest image path against the project root."""
    candidate = Path(str(raw_path).strip())
    if not candidate.is_absolute():
        candidate = root / candidate
    return Path(os.path.normpath(str(candidate)))


def _require_unique(frame: pd.DataFrame, column: str, label: str) -> None:
    """Raise when ``column`` contains duplicated values."""
    duplicated = frame[frame[column].duplicated(keep=False)]
    if len(duplicated):
        examples = sorted(set(duplicated[column].tolist()))[:3]
        raise AuditedManifestError(
            f"{label} must be unique - {len(duplicated)} record(s) share a value "
            f"(examples: {examples})."
        )


def _require_single_split(frame: pd.DataFrame, column: str, label: str) -> None:
    """Raise when a group/hash is assigned to more than one split."""
    spans = frame.groupby(column)["split"].nunique()
    offenders = spans[spans > 1]
    if len(offenders):
        examples = offenders.index.tolist()[:3]
        raise AuditedManifestError(
            f"Leakage detected: {label} spans more than one split "
            f"({len(offenders)} offender(s), examples: {examples})."
        )


def _validate_audited_manifest(
    frame: pd.DataFrame,
    expected_classes: Sequence[str],
    root: Path,
) -> list[str]:
    """Validate the audited manifest and return the resolved class order.

    Every check raises :class:`AuditedManifestError` with an actionable
    message.  Nothing is repaired, dropped or re-assigned silently.
    """
    missing_columns = [
        column for column in AUDITED_MANIFEST_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise AuditedManifestError(
            f"The audited manifest is missing required column(s): {missing_columns}."
        )

    if len(frame) == 0:
        raise AuditedManifestError("The audited manifest is empty.")

    # -- class space -------------------------------------------------------
    expected = [str(code) for code in expected_classes]
    if not expected or len(set(expected)) != len(expected):
        raise AuditedManifestError(
            f"The expected class order must be a non-empty list of unique codes, "
            f"got {expected}."
        )

    labels = frame["canonical_label"].astype(str).str.strip()
    blank = frame[labels == ""]
    if len(blank):
        raise AuditedManifestError(
            f"{len(blank)} record(s) carry an empty canonical_label."
        )

    observed = sorted(set(labels.tolist()))
    if observed != sorted(expected):
        missing = sorted(set(expected) - set(observed))
        unexpected = sorted(set(observed) - set(expected))
        raise AuditedManifestError(
            f"The canonical class set of the audited manifest does not match the "
            f"expected {len(expected)}-class taxonomy "
            f"(missing: {missing}, unexpected: {unexpected})."
        )

    # -- datasets ----------------------------------------------------------
    datasets = sorted(set(frame["dataset"].astype(str).str.strip().tolist()))
    unexpected_datasets = [
        name for name in datasets if name not in AUDITED_MANIFEST_DATASETS
    ]
    if unexpected_datasets:
        raise AuditedManifestError(
            f"The audited manifest may only contain "
            f"{list(AUDITED_MANIFEST_DATASETS)}; found {unexpected_datasets}."
        )

    # -- identifiers -------------------------------------------------------
    for column, label in (
        ("image_id", "image_id"),
        ("image_path", "image_path"),
        ("sha256", "sha256"),
    ):
        blank = frame[frame[column].astype(str).str.strip() == ""]
        if len(blank):
            raise AuditedManifestError(
                f"{len(blank)} record(s) carry an empty {label}."
            )

    _require_unique(frame, "image_id", "image_id")
    _require_unique(frame, "image_path", "image_path")

    # -- group ids ---------------------------------------------------------
    groups = frame["split_group_id"].astype(str).str.strip()
    blank = frame[groups == ""]
    if len(blank):
        raise AuditedManifestError(
            f"{len(blank)} record(s) carry an empty split_group_id - a record "
            f"without a group id cannot be assigned to a split safely."
        )

    # -- splits ------------------------------------------------------------
    splits = frame["split"].astype(str).str.strip()
    blank = frame[splits == ""]
    if len(blank):
        raise AuditedManifestError(
            f"{len(blank)} record(s) carry an empty split - refusing to assign "
            f"them to the training split by default."
        )
    unknown_splits = sorted(set(splits.tolist()) - set(AUDITED_SPLIT_NAMES))
    if unknown_splits:
        raise AuditedManifestError(
            f"Unknown split name(s) {unknown_splits}; expected one of "
            f"{list(AUDITED_SPLIT_NAMES)}."
        )

    # -- leakage -----------------------------------------------------------
    # The leakage checks come *before* the strict uniqueness checks so that a
    # hash that straddles two splits is reported as leakage rather than as a
    # generic duplicate.
    _require_single_split(
        frame.assign(split=splits), "split_group_id", "split_group_id"
    )
    _require_single_split(frame.assign(split=splits), "sha256", "sha256")

    # Note: a real PAD audited manifest's ``effective_split_group_id`` is renamed
    # to ``split_group_id`` by ``_normalise_pad_audited_columns`` before this
    # validator runs, so cross-split effective groups are caught by the shared
    # ``split_group_id`` single-split check above.  No separate effective-group
    # check is asserted here; the rename path is what executes the validation.
    _require_unique(frame, "sha256", "sha256")

    # -- images on disk ----------------------------------------------------
    missing_files: list[str] = []
    for raw in frame["image_path"].astype(str).tolist():
        if not _resolve_manifest_path(raw, root).exists():
            missing_files.append(raw)
            if len(missing_files) >= 5:
                break
    if missing_files:
        raise AuditedManifestError(
            f"{len(missing_files)} image file(s) referenced by the audited manifest "
            f"do not exist (examples: {missing_files[:5]})."
        )

    return expected


def _dataset_root_from_paths(
    paths: list[str],
    dataset: str,
    root: Path,
) -> str:
    """Derive the dataset root directory from the manifest image paths."""
    lowered = str(dataset).strip().lower()
    for raw in paths:
        parts = Path(str(raw).replace("\\", "/")).parts
        for index, part in enumerate(parts):
            if part.lower() == lowered:
                return str(_resolve_manifest_path("/".join(parts[: index + 1]), root))
    return str(root)


def _relative_to_dataset_root(path: str, dataset_root: Path) -> str:
    """Return ``path`` relative to the dataset root (loader semantics)."""
    candidate = Path(str(path))
    try:
        return str(candidate.relative_to(dataset_root))
    except ValueError:
        return str(candidate)


def prepare_data_from_audited_manifest(
    config: Any,
    manifest_path: str | Path,
    expected_classes: Sequence[str] = UNIFIED_CLASSES,
) -> PreparedData:
    """Prepare the training data from an already audited master manifest.

    The audited manifest (``reports/dataset_inspection/master_dataset_manifest_split.csv``)
    has already been harmonised, deduplicated and split with a leakage-safe
    group-stratified procedure.  This function therefore **reuses that split
    verbatim**: it never re-splits, never re-runs the duplicate detection and
    never touches the raw dataset loaders.

    What it does:

    1. validates the manifest against the documented contract (columns, class
       space, dataset names, identifier uniqueness, SHA uniqueness, split
       names, group/hash integrity and the presence of every image file),
    2. adapts the manifest to the column layout the existing code expects,
    3. computes the class weights from the **training split only**,
    4. returns the regular :class:`PreparedData` object.

    The original manifest file is never modified.

    Parameters
    ----------
    config:
        The project configuration (used for the project root and for the
        class-weighting settings).
    manifest_path:
        Path to the audited manifest CSV.
    expected_classes:
        The class order the model head must use.  Defaults to the 7-class
        unified taxonomy.

    Returns
    -------
    PreparedData
    """
    path = Path(manifest_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audited manifest not found: {path}")

    root = _project_root_from_config(config)

    # Everything is read as text: the audited manifest contains no numeric
    # columns and mixed types would silently change the identifiers.
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)

    class_names = _validate_audited_manifest(frame, expected_classes, root)
    class_index_of = {code: index for index, code in enumerate(class_names)}

    warnings: list[str] = []

    # The root directory of each dataset, derived from the manifest paths.
    dataset_roots: dict[str, Path] = {}
    for dataset, subset in frame.groupby("dataset"):
        dataset_roots[str(dataset)] = Path(
            _dataset_root_from_paths(
                subset["image_path"].astype(str).tolist(), str(dataset), root
            )
        )

    # -- adapt to the canonical manifest layout ----------------------------
    adapted = pd.DataFrame()
    adapted["sample_id"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_id"].astype(str).str.strip()
    )
    adapted["dataset"] = frame["dataset"].astype(str).str.strip()
    # ``image_path`` becomes the resolved absolute path (as in the regular
    # loader) so that the DataLoader finds the images regardless of the
    # working directory; the original manifest value is kept in
    # ``relative_path`` / ``image_path_source``.
    adapted["image_path"] = [
        str(_resolve_manifest_path(raw, root))
        for raw in frame["image_path"].astype(str).tolist()
    ]
    adapted["relative_path"] = [
        _relative_to_dataset_root(
            str(_resolve_manifest_path(raw, root)),
            dataset_roots[str(dataset)],
        )
        for raw, dataset in zip(
            frame["image_path"].astype(str).tolist(),
            frame["dataset"].astype(str).tolist(),
        )
    ]
    adapted["image_path_source"] = frame["image_path"].astype(str).str.strip()
    adapted["original_id"] = frame["image_id"].astype(str).str.strip()
    adapted["native_label"] = frame["native_label"].astype(str).str.strip()
    adapted["native_label_norm"] = adapted["native_label"].str.lower()
    adapted["unified_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["unified_label_valid"] = True
    adapted["class_index"] = [
        class_index_of[str(label).strip()]
        for label in frame["canonical_label"].tolist()
    ]
    adapted["group_id"] = frame["split_group_id"].astype(str).str.strip()
    adapted["group_type"] = "lesion"
    adapted["source"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_path"].astype(str).str.strip()
    )
    adapted["split"] = [
        _AUDITED_SPLIT_TO_INTERNAL[str(value).strip()]
        for value in frame["split"].tolist()
    ]

    # -- preserve the audited provenance columns ---------------------------
    adapted["split_group_id"] = frame["split_group_id"].astype(str).str.strip()
    adapted["lesion_id"] = frame["lesion_id"].astype(str).str.strip()
    adapted["patient_id"] = frame["patient_id"].astype(str).str.strip()
    adapted["canonical_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["phash_group"] = frame["phash_group"].astype(str).str.strip()
    adapted["split_eligible"] = frame["split_eligible"].astype(str).str.strip()
    adapted["label_status"] = frame["label_status"].astype(str).str.strip()
    adapted["sha256"] = frame["sha256"].astype(str).str.strip()
    adapted["split_audited"] = frame["split"].astype(str).str.strip()

    manifest_frame = ManifestSchema.normalise(adapted)

    # -- clinical metadata -------------------------------------------------
    # The audited manifest carries no metadata column, so the clinical
    # annotations are joined onto it from the per-dataset source files.
    # The join is a pure left-join on ``image_id``: it cannot add, remove,
    # reorder or re-split a row.
    join_result = join_metadata(manifest_frame, root)
    manifest_frame = join_result.frame
    metadata_records = join_result.records

    # The dataset reads the metadata record from the manifest's ``metadata``
    # column, so the joined record is serialised into it.  The record is
    # stored as JSON so the column stays a single, type-stable value.
    import json as _json

    manifest_frame["metadata"] = [
        _json.dumps(record, sort_keys=True) for record in metadata_records
    ]
    manifest_frame["has_metadata"] = [
        bool(flag) for flag in metadata_presence(metadata_records)
    ]

    # -- split frames ------------------------------------------------------
    train_frame = manifest_frame[manifest_frame["split"] == "train"].reset_index(drop=True)
    val_frame = manifest_frame[manifest_frame["split"] == "val"].reset_index(drop=True)
    test_frame = manifest_frame[manifest_frame["split"] == "test"].reset_index(drop=True)

    if len(train_frame) == 0:
        raise AuditedManifestError(
            "The audited manifest contains no training record."
        )
    if len(val_frame) == 0:
        raise AuditedManifestError(
            "The audited manifest contains no validation record."
        )

    # -- provenance warnings ----------------------------------------------
    ineligible = manifest_frame[
        ~manifest_frame["split_eligible"].str.lower().isin({"true", "1"})
    ]
    if len(ineligible):
        raise AuditedManifestError(
            f"{len(ineligible)} record(s) are marked split_eligible=False - they "
            f"were never audited for the split and must not enter training."
        )

    unexpected_status = sorted(
        set(manifest_frame["label_status"].tolist()) - {"VALIDATED_7_CLASS"}
    )
    if unexpected_status:
        warnings.append(
            f"The audited manifest contains label status value(s) {unexpected_status} "
            f"other than 'VALIDATED_7_CLASS'."
        )

    # -- class weights (train split only) ---------------------------------
    weighting = config.get("training.class_weighting", {}) or {}
    strategy = str(weighting.get("strategy", "effective_number"))
    beta = float(weighting.get("beta", 0.999))
    cap = float(weighting.get("cap", 10.0))
    normalize = bool(weighting.get("normalize_weights", True))

    train_labels = [int(value) for value in train_frame["class_index"].tolist()]
    class_weights = None
    if train_labels:
        from models.losses import compute_class_weights

        class_weights = compute_class_weights(
            train_labels,
            num_classes=len(class_names),
            strategy=strategy,
            beta=beta,
            cap=cap,
            normalize=normalize,
        )

    # -- harmonisation result (the audit already did this work) -----------
    compatibilities: list[DatasetCompatibility] = []
    for dataset, subset in manifest_frame.groupby("dataset"):
        class_counts: dict[str, int] = {}
        for label, number in subset["unified_label"].value_counts().items():
            class_counts[str(label)] = int(number)
        compatibilities.append(
            DatasetCompatibility(
                dataset=str(dataset),
                available=True,
                num_samples=len(subset),
                native_classes=sorted(set(subset["native_label"].tolist())),
                mapped_classes=sorted(set(subset["unified_label"].tolist())),
                excluded_classes=[],
                unmapped_classes=[],
                class_counts=dict(
                    sorted(class_counts.items(), key=lambda kv: -kv[1])
                ),
                excluded_counts={},
                has_metadata=False,
                metadata_fields=[],
                notes=[
                    "Loaded from the audited master manifest - the native to "
                    "unified mapping was applied during the audit and is not "
                    "recomputed here."
                ],
                root=str(dataset_roots.get(str(dataset), root)),
            )
        )

    harmonisation = HarmonisationResult(
        frame=manifest_frame,
        compatibilities=compatibilities,
        label_mappings={},
        class_list=list(class_names),
        warnings=[
            "The harmonisation was performed by the audit; the manifest's "
            "canonical_label column is used verbatim as the unified label."
        ],
    )

    split_result = SplitResult(
        frame=manifest_frame,
        assignments={
            str(sample_id): str(split)
            for sample_id, split in zip(
                manifest_frame["sample_id"], manifest_frame["split"]
            )
        },
        group_assignments={
            str(group_id): str(split)
            for group_id, split in zip(
                manifest_frame["group_id"], manifest_frame["split"]
            )
        },
        warnings=[],
    )

    warnings.append(
        f"Audited manifest loaded from {path} - {len(manifest_frame)} records. "
        f"The existing split is reused verbatim; no new split was generated."
    )
    warnings.append(
        "Duplicate detection was not re-run: the manifest has already been "
        "audited and cleaned for exact and near duplicates."
    )
    # -- clinical metadata encoder (train split only) ----------------------
    metadata_config = MetadataConfig.from_config(config)
    metadata_encoder: MetadataEncoder | None = None

    # The encoder is fitted on the TRAINING split only.  Fitting on the whole
    # manifest would leak the validation and test distributions into the
    # fitted medians and vocabularies.
    train_metadata_records = [
        record
        for record, split in zip(metadata_records, manifest_frame["split"])
        if str(split) == "train"
    ]

    has_any_metadata = any(
        metadata_presence([record])[0] for record in train_metadata_records
    )

    if has_any_metadata:
        metadata_encoder = MetadataEncoder(metadata_config)
        metadata_encoder.fit(train_metadata_records)
        warnings.append(
            f"metadata encoder fitted on the training split only "
            f"({len(train_metadata_records)} records, "
            f"output_dim={metadata_encoder.output_dim}); "
            f"{join_result.coverage.get('age_present', 0)} rows carry an age, "
            f"{join_result.coverage.get('sex_present', 0)} a sex and "
            f"{join_result.coverage.get('location_normalized_usable', 0)} "
            "a usable normalised location"
        )
    else:
        warnings.append(
            "No clinical metadata was found in the training split - the "
            "metadata branch stays disabled."
        )

    warnings.extend(join_result.warnings)
    for dataset, summary in join_result.coverage.get("location_mapping", {}).items():
        warnings.append(
            f"location mapping for {dataset}: "
            f"{summary['mapped']}/{summary['total']} values mapped, "
            f"{summary['unmapped']} unmapped, {summary['missing']} missing "
            f"({summary['mapped_fraction']:.1%} usable)"
        )

    return PreparedData(
        manifest=manifest_frame,
        split_result=split_result,
        harmonisation=harmonisation,
        dedup=None,
        class_names=list(class_names),
        metadata_encoder=metadata_encoder,
        class_weights=class_weights,
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        warnings=warnings,
        split_path=path,
        compatibility_report_path=None,
    )


def prepare_data_from_pad_audited_split(
    config: Any,
    manifest_path: str | Path,
    expected_classes: Sequence[str] = ["MEL", "NV", "BCC", "AKIEC", "BKL"],
) -> PreparedData:
    """Prepare the training data for PAD-UFES-20 from an audited split.

    This function reuses the split verbatim (never re-splits, never re-dedups,
    never touches raw loaders), validates against the audited contract, and
    enforces the 5-class head with SCC excluded.
    """
    path = Path(manifest_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"PAD audited split artifact not found: {path}")

    root = _project_root_from_config(config)

    # Read as text to preserve identifiers
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)

    # Normalise real PAD audited artifact columns to canonical pipeline names.
    frame = _normalise_pad_audited_columns(frame)

    # Validate classes
    expected = [str(code) for code in expected_classes]

    # SCC is strictly excluded
    if "SCC" in expected:
        raise ValueError("SCC must be excluded from the PAD 5-class head.")

    # Validate against AuditedManifest contract (reused for PAD)
    class_names = _validate_audited_manifest(frame, expected_classes, root)
    class_index_of = {code: index for index, code in enumerate(class_names)}

    # Patient-level split isolation: no patient may appear in more than one
    # split, otherwise patient-level clinical information leaks across splits.
    # This is PAD-specific and is intentionally not part of the shared
    # _validate_audited_manifest (which checks lesion-level split_group_id).
    patient_ids = frame["patient_id"].astype(str).str.strip()
    splits = frame["split"].astype(str).str.strip()
    patient_frame = pd.DataFrame({"patient_id": patient_ids, "split": splits})
    patient_frame = patient_frame[patient_frame["patient_id"] != ""]
    if len(patient_frame):
        patient_splits = patient_frame.groupby("patient_id")["split"].nunique()
        offending_patients = patient_splits[patient_splits > 1]
        if len(offending_patients):
            raise AuditedManifestError(
                "Patient-level split isolation violated: "
                f"{len(offending_patients)} patient(s) appear in more than one "
                f"split (examples: {offending_patients.index.tolist()[:3]}). "
                "All images of a patient must share a single split."
            )

    warnings: list[str] = []

    # Dataset roots
    dataset_roots: dict[str, Path] = {}
    for dataset, subset in frame.groupby("dataset"):
        dataset_roots[str(dataset)] = Path(
            _dataset_root_from_paths(
                subset["image_path"].astype(str).tolist(), str(dataset), root
            )
        )

    # Adapt to canonical layout
    adapted = pd.DataFrame()
    adapted["sample_id"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_id"].astype(str).str.strip()
    )
    adapted["dataset"] = frame["dataset"].astype(str).str.strip()
    adapted["image_path"] = [
        str(_resolve_manifest_path(raw, root))
        for raw in frame["image_path"].astype(str).tolist()
    ]
    adapted["relative_path"] = [
        _relative_to_dataset_root(
            str(_resolve_manifest_path(raw, root)),
            dataset_roots[str(dataset)],
        )
        for raw, dataset in zip(
            frame["image_path"].astype(str).tolist(),
            frame["dataset"].astype(str).tolist(),
        )
    ]
    adapted["image_path_source"] = frame["image_path"].astype(str).str.strip()
    adapted["original_id"] = frame["image_id"].astype(str).str.strip()
    adapted["native_label"] = frame["native_label"].astype(str).str.strip()
    adapted["native_label_norm"] = adapted["native_label"].str.lower()
    adapted["unified_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["unified_label_valid"] = True
    adapted["class_index"] = [
        class_index_of[str(label).strip()]
        for label in frame["canonical_label"].tolist()
    ]
    adapted["group_id"] = frame["split_group_id"].astype(str).str.strip()
    adapted["group_type"] = "lesion"
    adapted["source"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_path"].astype(str).str.strip()
    )
    adapted["split"] = [
        _AUDITED_SPLIT_TO_INTERNAL[str(value).strip()]
        for value in frame["split"].tolist()
    ]

    # Provenance
    for col in [
        "split_group_id", "lesion_id", "patient_id", "canonical_label",
        "phash_group", "split_eligible", "label_status", "sha256"
    ]:
        adapted[col] = frame[col].astype(str).str.strip()
    adapted["split_audited"] = frame["split"].astype(str).str.strip()

    manifest_frame = ManifestSchema.normalise(adapted)

    # Metadata
    join_result = join_metadata(manifest_frame, root)
    manifest_frame = join_result.frame
    metadata_records = join_result.records

    # PAD experimental fields.  These are attached directly from the source CSV,
    # keyed by image_id (original_id) so the fields land on the correct record
    # regardless of row order.  Positional alignment (frame.iloc[i]) is fragile:
    # any reordering of the manifest or the metadata records would silently
    # attach the wrong experimental fields.
    experimental_fields = ["region", "itch", "hurt", "bleed", "elevation"]
    present_fields = [field for field in experimental_fields if field in frame.columns]
    missing_fields = [field for field in experimental_fields if field not in frame.columns]

    # Per-field coverage: a field counts as present only when it carries a real
    # value (never the missing/unknown placeholder).
    pad_field_coverage = {field: 0 for field in experimental_fields}
    missing_placeholder = {"", "nan", "none", "null", "na", "n/a", "unknown", "unk"}

    source_by_id = {
        str(raw_row["image_id"]).strip(): raw_row
        for _, raw_row in frame.iterrows()
    }

    for original_id, record in zip(
        manifest_frame["original_id"].astype(str).tolist(), metadata_records
    ):
        image_id = original_id.strip()
        if image_id not in source_by_id:
            raise AuditedManifestError(
                f"PAD audited manifest has no source row for image_id "
                f"{image_id!r}; cannot attach experimental metadata fields."
            )
        raw_row = source_by_id[image_id]
        for field in present_fields:
            value = raw_row[field]
            text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value).strip()
            record[field] = text
            if text.lower() not in missing_placeholder:
                pad_field_coverage[field] += 1

    import json as _json
    manifest_frame["metadata"] = [_json.dumps(r, sort_keys=True) for r in metadata_records]
    manifest_frame["has_metadata"] = [bool(f) for f in metadata_presence(metadata_records)]

    # PAD experimental field provenance / coverage, reported alongside the
    # HAM/ISIC coverage produced by join_metadata().
    pad_coverage = {
        "experimental_fields": list(experimental_fields),
        "present_fields": list(present_fields),
        "missing_fields": list(missing_fields),
        "coverage": pad_field_coverage,
    }
    for field in missing_fields:
        warnings.append(
            f"PAD experimental field '{field}' is absent from the audited "
            "manifest source columns and will be encoded as <MISSING>."
        )

    total = len(manifest_frame)
    for field in experimental_fields:
        present = pad_field_coverage[field]
        fraction = (present / total) if total else 0.0
        warnings.append(
            f"PAD experimental field '{field}': {present}/{total} rows "
            f"({fraction:.1%}) carry a value."
        )

    join_result.coverage["pad_experimental_fields"] = pad_coverage

    # Splits
    train_frame = manifest_frame[manifest_frame["split"] == "train"].reset_index(drop=True)
    val_frame = manifest_frame[manifest_frame["split"] == "val"].reset_index(drop=True)
    test_frame = manifest_frame[manifest_frame["split"] == "test"].reset_index(drop=True)

    # Class weights (train only)
    train_labels = [int(value) for value in train_frame["class_index"].tolist()]
    class_weights = None
    if train_labels:
        from models.losses import compute_class_weights
        class_weights = compute_class_weights(
            train_labels,
            num_classes=len(class_names),
        )

    # Harmonisation
    harmonisation = HarmonisationResult(
        frame=manifest_frame,
        compatibilities=[],
        label_mappings={},
        class_list=list(class_names),
        warnings=["PAD-UFES-20 split reused from audit."],
    )

    # Split Result
    split_result = SplitResult(
        frame=manifest_frame,
        assignments={
            str(s_id): str(s)
            for s_id, s in zip(manifest_frame["sample_id"], manifest_frame["split"])
        },
        group_assignments={
            str(g_id): str(s)
            for g_id, s in zip(manifest_frame["group_id"], manifest_frame["split"])
        },
        warnings=[],
    )

    # Metadata encoder (train split only)
    # The PAD 5-class experiment uses a specific metadata profile separate
    # from the legacy / HAM10000 / ISIC defaults.
    metadata_config = MetadataConfig(
        numerical=["age"],
        categorical=["localization", "itch", "hurt", "bleed", "elevation"],
        field_aliases={"region": "localization"},
    )
    metadata_encoder: MetadataEncoder | None = None

    train_metadata_records = [
        record
        for record, split in zip(metadata_records, manifest_frame["split"])
        if str(split) == "train"
    ]

    has_any_metadata = any(
        metadata_presence([record])[0] for record in train_metadata_records
    )

    if has_any_metadata:
        metadata_encoder = MetadataEncoder(metadata_config)
        metadata_encoder.fit(train_metadata_records)
        warnings.append(
            f"metadata encoder fitted on the training split only "
            f"({len(train_metadata_records)} records, "
            f"output_dim={metadata_encoder.output_dim})"
        )
    else:
        warnings.append(
            "No clinical metadata was found in the training split - the "
            "metadata branch stays disabled."
        )

    warnings.extend(join_result.warnings)

    return PreparedData(
        manifest=manifest_frame,
        split_result=split_result,
        harmonisation=harmonisation,
        dedup=None,
        class_names=list(class_names),
        metadata_encoder=metadata_encoder,
        class_weights=class_weights,
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        warnings=warnings,
        split_path=path,
    )


class V3ManifestError(ValueError):
    """Raised when the V3 manifest violates its documented contract."""


def _validate_v3_manifest(
    frame: pd.DataFrame,
    expected_classes: Sequence[str],
    root: Path,
) -> list[str]:
    """Validate the V3 manifest and return the resolved class order."""
    missing_columns = [
        column for column in V3_MANIFEST_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise V3ManifestError(
            f"The V3 manifest is missing required column(s): {missing_columns}."
        )

    if len(frame) == 0:
        raise V3ManifestError("The V3 manifest is empty.")

    # -- eligibility and review status -------------------------------------
    eligible_mask = (
        frame["training_eligible"].astype(str).str.strip().str.lower().isin({"true", "1"})
        & (frame["review_status"].astype(str).str.strip() == "OK")
    )
    ineligible_count = int((~eligible_mask).sum())
    if ineligible_count > 0:
        raise V3ManifestError(
            f"{ineligible_count} record(s) in the V3 manifest are not training-eligible "
            f"or have review_status != 'OK'."
        )

    # -- class space -------------------------------------------------------
    expected = [str(code) for code in expected_classes]
    if not expected or len(set(expected)) != len(expected):
        raise V3ManifestError(
            f"The expected class order must be a non-empty list of unique codes, "
            f"got {expected}."
        )

    labels = frame["canonical_label"].astype(str).str.strip()
    blank = frame[labels == ""]
    if len(blank):
        raise V3ManifestError(
            f"{len(blank)} record(s) carry an empty canonical_label."
        )

    observed = sorted(set(labels.tolist()))
    if observed != sorted(expected):
        missing = sorted(set(expected) - set(observed))
        unexpected = sorted(set(observed) - set(expected))
        raise V3ManifestError(
            f"The canonical class set of the V3 manifest does not match the "
            f"expected {len(expected)}-class taxonomy "
            f"(missing: {missing}, unexpected: {unexpected})."
        )

    # -- datasets ----------------------------------------------------------
    datasets = sorted(set(frame["dataset"].astype(str).str.strip().tolist()))
    unexpected_datasets = [
        name for name in datasets if name not in V3_MANIFEST_DATASETS
    ]
    if unexpected_datasets:
        raise V3ManifestError(
            f"The V3 manifest may only contain valid datasets; found {unexpected_datasets}."
        )

    # -- identifiers -------------------------------------------------------
    for column, label in (
        ("image_id", "image_id"),
        ("image_path", "image_path"),
        ("sha256", "sha256"),
        ("effective_split_group_id", "effective_split_group_id"),
    ):
        blank = frame[frame[column].astype(str).str.strip() == ""]
        if len(blank):
            raise V3ManifestError(
                f"{len(blank)} record(s) carry an empty {label}."
            )

    _require_unique(frame, "image_id", "image_id")
    _require_unique(frame, "image_path", "image_path")

    # -- splits ------------------------------------------------------------
    splits = frame["split"].astype(str).str.strip()
    blank = frame[splits == ""]
    if len(blank):
        raise V3ManifestError(
            f"{len(blank)} record(s) carry an empty split."
        )
    unknown_splits = sorted(set(splits.tolist()) - set(AUDITED_SPLIT_NAMES))
    if unknown_splits:
        raise V3ManifestError(
            f"Unknown split name(s) {unknown_splits}; expected one of "
            f"{list(AUDITED_SPLIT_NAMES)}."
        )

    # -- leakage -----------------------------------------------------------
    # sha256 policy runs before the group check so that a content hash that
    # straddles splits is reported as leakage (case 3) even when the group id
    # is shared.
    sha256_frame = frame.assign(split=splits)
    for sha, subset in sha256_frame.groupby("sha256"):
        groups = set(
            subset["effective_split_group_id"].astype(str).str.strip().tolist()
        )
        sha_splits = set(subset["split"].astype(str).str.strip().tolist())
        labels = set(subset["canonical_label"].astype(str).str.strip().tolist())
        if len(groups) > 1:
            raise V3ManifestError(
                f"sha256 {sha} appears across {len(groups)} effective_split_group_id "
                f"value(s) ({sorted(groups)[:3]}); a content hash is tied to one "
                f"lesion group."
            )
        if len(sha_splits) > 1:
            raise V3ManifestError(
                f"Leakage detected: sha256 {sha} spans more than one split "
                f"({sorted(sha_splits)})."
            )
        if len(labels) > 1:
            raise V3ManifestError(
                f"Conflicting canonical labels for sha256 {sha}: {sorted(labels)}."
            )

    # effective_split_group_id must stay in a single split (no group straddles
    # splits).
    _require_single_split(
        sha256_frame, "effective_split_group_id", "effective_split_group_id"
    )

    # -- images on disk ----------------------------------------------------
    missing_files: list[str] = []
    for raw in frame["image_path"].astype(str).tolist():
        if not _resolve_manifest_path(raw, root).exists():
            missing_files.append(raw)
            if len(missing_files) >= 5:
                break
    if missing_files:
        raise V3ManifestError(
            f"{len(missing_files)} image file(s) referenced by the V3 manifest "
            f"do not exist (examples: {missing_files[:5]})."
        )

    return expected


def prepare_data_from_v3_manifest(
    config: Any,
    manifest_path: str | Path,
    expected_classes: Sequence[str] = UNIFIED_CLASSES,
) -> PreparedData:
    """Prepare the training data from a V3 audited master manifest."""
    path = Path(manifest_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"V3 manifest not found: {path}")

    root = _project_root_from_config(config)
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)

    class_names = _validate_v3_manifest(frame, expected_classes, root)
    class_index_of = {code: index for index, code in enumerate(class_names)}

    warnings: list[str] = []

    dataset_roots: dict[str, Path] = {}
    for dataset, subset in frame.groupby("dataset"):
        dataset_roots[str(dataset)] = Path(
            _dataset_root_from_paths(
                subset["image_path"].astype(str).tolist(), str(dataset), root
            )
        )

    adapted = pd.DataFrame()
    adapted["sample_id"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_id"].astype(str).str.strip()
    )
    adapted["dataset"] = frame["dataset"].astype(str).str.strip()
    adapted["image_path"] = [
        str(_resolve_manifest_path(raw, root))
        for raw in frame["image_path"].astype(str).tolist()
    ]
    adapted["relative_path"] = [
        _relative_to_dataset_root(
            str(_resolve_manifest_path(raw, root)),
            dataset_roots[str(dataset)],
        )
        for raw, dataset in zip(
            frame["image_path"].astype(str).tolist(),
            frame["dataset"].astype(str).tolist(),
        )
    ]
    adapted["image_path_source"] = frame["image_path"].astype(str).str.strip()
    adapted["original_id"] = frame["image_id"].astype(str).str.strip()
    adapted["native_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["native_label_norm"] = adapted["native_label"].str.lower()
    adapted["unified_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["unified_label_valid"] = True
    adapted["class_index"] = [
        class_index_of[str(label).strip()]
        for label in frame["canonical_label"].tolist()
    ]
    adapted["group_id"] = frame["effective_split_group_id"].astype(str).str.strip()
    adapted["group_type"] = "lesion"
    adapted["source"] = (
        frame["dataset"].astype(str).str.strip()
        + ":"
        + frame["image_path"].astype(str).str.strip()
    )
    adapted["split"] = [
        _AUDITED_SPLIT_TO_INTERNAL[str(value).strip()]
        for value in frame["split"].tolist()
    ]

    # Preserve provenance columns
    adapted["effective_split_group_id"] = frame["effective_split_group_id"].astype(str).str.strip()
    adapted["split_group_id"] = frame["split_group_id"].astype(str).str.strip()
    adapted["canonical_label"] = frame["canonical_label"].astype(str).str.strip()
    adapted["sha256"] = frame["sha256"].astype(str).str.strip()
    adapted["training_eligible"] = frame["training_eligible"].astype(str).str.strip()
    adapted["review_status"] = frame["review_status"].astype(str).str.strip()
    adapted["split_audited"] = frame["split"].astype(str).str.strip()

    manifest_frame = ManifestSchema.normalise(adapted)

    join_result = join_metadata(manifest_frame, root)
    manifest_frame = join_result.frame
    metadata_records = join_result.records

    import json as _json

    manifest_frame["metadata"] = [
        _json.dumps(record, sort_keys=True) for record in metadata_records
    ]
    manifest_frame["has_metadata"] = [
        bool(flag) for flag in metadata_presence(metadata_records)
    ]

    train_frame = manifest_frame[manifest_frame["split"] == "train"].reset_index(drop=True)
    val_frame = manifest_frame[manifest_frame["split"] == "val"].reset_index(drop=True)
    test_frame = manifest_frame[manifest_frame["split"] == "test"].reset_index(drop=True)

    if len(train_frame) == 0:
        raise V3ManifestError("The V3 manifest contains no training record.")
    if len(val_frame) == 0:
        raise V3ManifestError("The V3 manifest contains no validation record.")

    weighting = config.get("training.class_weighting", {}) or {}
    strategy = str(weighting.get("strategy", "effective_number"))
    beta = float(weighting.get("beta", 0.999))
    cap = float(weighting.get("cap", 10.0))
    normalize = bool(weighting.get("normalize_weights", True))

    train_labels = [int(value) for value in train_frame["class_index"].tolist()]
    class_weights = None
    if train_labels:
        from models.losses import compute_class_weights

        class_weights = compute_class_weights(
            train_labels,
            num_classes=len(class_names),
            strategy=strategy,
            beta=beta,
            cap=cap,
            normalize=normalize,
        )

    compatibilities: list[DatasetCompatibility] = []
    for dataset, subset in manifest_frame.groupby("dataset"):
        class_counts: dict[str, int] = {}
        for label, number in subset["unified_label"].value_counts().items():
            class_counts[str(label)] = int(number)
        compatibilities.append(
            DatasetCompatibility(
                dataset=str(dataset),
                available=True,
                num_samples=len(subset),
                native_classes=sorted(set(subset["native_label"].tolist())),
                mapped_classes=sorted(set(subset["unified_label"].tolist())),
                excluded_classes=[],
                unmapped_classes=[],
                class_counts=dict(
                    sorted(class_counts.items(), key=lambda kv: -kv[1])
                ),
                excluded_counts={},
                has_metadata=False,
                metadata_fields=[],
                notes=["Loaded from V3 audited master manifest."],
                root=str(dataset_roots.get(str(dataset), root)),
            )
        )

    harmonisation = HarmonisationResult(
        frame=manifest_frame,
        compatibilities=compatibilities,
        label_mappings={},
        class_list=list(class_names),
        warnings=["Harmonisation performed by V3 pipeline."],
    )

    split_result = SplitResult(
        frame=manifest_frame,
        assignments={
            str(sample_id): str(split)
            for sample_id, split in zip(
                manifest_frame["sample_id"], manifest_frame["split"]
            )
        },
        group_assignments={
            str(group_id): str(split)
            for group_id, split in zip(
                manifest_frame["group_id"], manifest_frame["split"]
            )
        },
        warnings=[],
    )

    warnings.append(f"V3 manifest loaded from {path} - {len(manifest_frame)} records.")

    metadata_config = MetadataConfig.from_config(config)
    metadata_encoder: MetadataEncoder | None = None

    train_metadata_records = [
        record
        for record, split in zip(metadata_records, manifest_frame["split"])
        if str(split) == "train"
    ]

    has_any_metadata = any(
        metadata_presence([record])[0] for record in train_metadata_records
    )

    if has_any_metadata:
        metadata_encoder = MetadataEncoder(metadata_config)
        metadata_encoder.fit(train_metadata_records)

    return PreparedData(
        manifest=manifest_frame,
        split_result=split_result,
        harmonisation=harmonisation,
        dedup=None,
        class_names=list(class_names),
        metadata_encoder=metadata_encoder,
        class_weights=class_weights,
        train_frame=train_frame,
        val_frame=val_frame,
        test_frame=test_frame,
        warnings=warnings,
        split_path=path,
        compatibility_report_path=None,
    )

def _extract_metadata_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Parse the JSON metadata column into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    for raw in frame.get("metadata", pd.Series(dtype=str)).tolist():
        record: dict[str, Any] = {}
        if raw and isinstance(raw, str) and raw.strip() not in {"", "nan", "None"}:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    record = parsed
            except json.JSONDecodeError:
                record = {}
        records.append(record)
    return records


def build_dataloaders(
    prepared: PreparedData,
    config: Any,
    batch_size: int | None = None,
    train: bool = True,
    shuffle_train: bool = True,
    use_sampler: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build the train, validation and test DataLoaders.

    The metadata encoder is attached **only** to the loaders whose split
    carries clinical metadata; the other datasets keep an all-zero metadata
    vector so the model learns the dedicated "no metadata" embedding.
    """
    from data.datasets import SkinCancerDataset, collate_batch

    preprocess_config = PreprocessConfig.from_config(config)
    augmentation_config = AugmentationConfig.from_config(config)

    batch_size = batch_size or int(config.get("training.batch_size", 16))
    num_workers = int(config.get("hardware.num_workers", 4))
    seed = int(config.get("project.seed", 42))
    pin_memory = bool(config.get("hardware.pin_memory", True))

    sampler = None
    if use_sampler:
        # Calculate sample weights for weighted random sampling
        labels = prepared.train_frame["class_index"].astype(int).values
        class_counts = np.bincount(labels, minlength=prepared.num_classes)
        # Avoid division by zero for empty classes
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(prepared.train_frame),
            replacement=True,
        )

    def _make(frame: pd.DataFrame, is_train: bool, sampler: WeightedRandomSampler | None = None) -> DataLoader:
        dataset = SkinCancerDataset(
            frame,
            preprocess_config=preprocess_config,
            augmentation_config=augmentation_config,
            train=is_train,
            metadata_encoder=prepared.metadata_encoder,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train and shuffle_train and sampler is None,
            sampler=sampler if is_train else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=is_train,
            collate_fn=collate_batch,
            worker_init_fn=seed_worker,
            generator=get_generator(seed) if (is_train and shuffle_train and sampler is None) else None,
            persistent_workers=bool(
                num_workers > 0 and config.get("hardware.persistent_workers", True)
            ),
        )

    train_loader = _make(prepared.train_frame, True, sampler=sampler)
    val_loader = _make(prepared.val_frame, False)
    test_loader = _make(prepared.test_frame, False)
    return train_loader, val_loader, test_loader
