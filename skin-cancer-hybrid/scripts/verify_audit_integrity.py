"""Verify the integrity of the audited dataset manifest.

Usage
-----
::

    python scripts/verify_audit_integrity.py
    python scripts/verify_audit_integrity.py --manifest <path>
    python scripts/verify_audit_integrity.py --json

The audited manifest is the project's ground truth for every experiment.  It is
**read-only**: this script only reads it and compares it against the documented
contract.  It never writes to the manifest and never re-splits it.

The check covers

1. the SHA-256 digest of the manifest file,
2. the row count,
3. the split distribution,
4. the class distribution overall and per split,
5. the dataset composition,
6. identifier uniqueness (``image_id``) and SHA uniqueness,
7. whether any split group or lesion spans more than one split,
8. whether every referenced image file exists on disk,
9. the presence of the V1/V2/V3 checkpoints that must be preserved.

Exit code ``0`` means the manifest matches the documented contract; ``1`` means
it drifted and **every downstream conclusion is invalid**.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFEST = "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv"

#: The documented contract for the audited manifest.
EXPECTED_SHA256 = "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2"
EXPECTED_ROWS = 21219
EXPECTED_SPLITS = {"train": 15024, "validation": 3077, "test": 3118}
EXPECTED_CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
EXPECTED_DATASETS = {"HAM10000": 10012, "ISIC2019": 11207}

#: Checkpoint sets that must never be modified or removed.
PRESERVED_CHECKPOINT_GLOBS = [
    "runs/hybrid_20261109-181003/checkpoints/*.pth",
    "runs/hybrid_full_20261108/**/checkpoints/*.pth",
    "runs/hybrid_v2_weighted_ce_20261108/**/checkpoints/*.pth",
    "runs/hybrid_smoke_20261108/**/checkpoints/*.pth",
    "runs/baseline_smoke_20261107/**/checkpoints/*.pth",
    "runs/_aborted_randominit_baseline_2026-11-06/checkpoints/*.pth",
]


def sha256_of(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(manifest_path: Path, root: Path) -> dict:
    """Run every integrity check and return a structured report."""
    report: dict = {
        "manifest": str(manifest_path),
        "checks": {},
        "errors": [],
        "warnings": [],
    }

    if not manifest_path.exists():
        report["errors"].append(f"manifest not found: {manifest_path}")
        report["ok"] = False
        return report

    # -- 1. digest ---------------------------------------------------------
    digest = sha256_of(manifest_path)
    report["checks"]["sha256"] = digest
    report["checks"]["sha256_expected"] = EXPECTED_SHA256
    report["checks"]["bytes"] = manifest_path.stat().st_size
    if digest != EXPECTED_SHA256:
        report["errors"].append(
            "manifest digest drifted: the audited split is no longer the "
            "audited split. Stop and restore it before running anything."
        )

    frame = pd.read_csv(manifest_path, keep_default_na=False, dtype=str)

    # -- 2. row count ------------------------------------------------------
    report["checks"]["rows"] = int(len(frame))
    if len(frame) != EXPECTED_ROWS:
        report["errors"].append(
            f"row count is {len(frame)}, expected {EXPECTED_ROWS}"
        )

    # -- 3. splits ---------------------------------------------------------
    splits = Counter(frame["split"].astype(str))
    report["checks"]["splits"] = dict(splits)
    for name, expected in EXPECTED_SPLITS.items():
        if splits.get(name, 0) != expected:
            report["errors"].append(
                f"split {name!r} has {splits.get(name, 0)} rows, expected {expected}"
            )

    # -- 4. classes --------------------------------------------------------
    classes = sorted(set(frame["canonical_label"].astype(str)))
    report["checks"]["classes"] = classes
    if classes != sorted(EXPECTED_CLASSES):
        report["errors"].append(
            f"canonical labels are {classes}, expected {sorted(EXPECTED_CLASSES)}"
        )

    class_split: dict[str, Counter] = defaultdict(Counter)
    for label, split in zip(frame["canonical_label"], frame["split"]):
        class_split[str(label)][str(split)] += 1
    report["checks"]["class_distribution"] = {
        label: dict(counts) for label, counts in sorted(class_split.items())
    }

    # -- 5. datasets -------------------------------------------------------
    datasets = Counter(frame["dataset"].astype(str))
    report["checks"]["datasets"] = dict(datasets)
    for name, expected in EXPECTED_DATASETS.items():
        if datasets.get(name, 0) != expected:
            report["errors"].append(
                f"dataset {name!r} has {datasets.get(name, 0)} rows, expected {expected}"
            )

    # -- 6. identifiers and hashes ----------------------------------------
    duplicate_ids = [
        image_id
        for image_id, count in Counter(frame["image_id"].astype(str)).items()
        if count > 1
    ]
    report["checks"]["duplicate_image_ids"] = len(duplicate_ids)
    if duplicate_ids:
        report["errors"].append(f"{len(duplicate_ids)} duplicate image ids")

    sha_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, sha in zip(frame["image_id"], frame["sha256"]):
        sha_groups[str(sha)].append(str(image_id))
    duplicated = {sha: ids for sha, ids in sha_groups.items() if len(ids) > 1}
    report["checks"]["duplicate_sha256_groups"] = len(duplicated)
    if duplicated:
        report["errors"].append(f"{len(duplicated)} duplicated sha256 groups")

    # -- 7. group integrity ------------------------------------------------
    group_splits: dict[str, set] = defaultdict(set)
    for group, split in zip(frame["split_group_id"], frame["split"]):
        group_splits[str(group)].add(str(split))
    spanning = [group for group, splitset in group_splits.items() if len(splitset) > 1]
    report["checks"]["split_groups"] = len(group_splits)
    report["checks"]["split_groups_spanning_splits"] = len(spanning)
    if spanning:
        report["errors"].append(
            f"{len(spanning)} split groups span more than one split"
        )

    lesion_splits: dict[str, set] = defaultdict(set)
    for lesion, split in zip(frame["lesion_id"], frame["split"]):
        lesion = str(lesion).strip()
        if lesion:
            lesion_splits[lesion].add(str(split))
    lesion_spanning = [lesion for lesion, s in lesion_splits.items() if len(s) > 1]
    report["checks"]["lesions"] = len(lesion_splits)
    report["checks"]["lesions_spanning_splits"] = len(lesion_spanning)
    if lesion_spanning:
        report["errors"].append(
            f"{len(lesion_spanning)} lesion ids span more than one split"
        )

    populated_patients = sum(
        1 for value in frame["patient_id"].astype(str) if value.strip()
    )
    report["checks"]["patient_id_populated"] = populated_patients
    if populated_patients:
        report["warnings"].append(
            f"{populated_patients} rows carry a patient id; the project "
            "documents that no patient identifiers exist in this data."
        )

    # -- 8. image availability --------------------------------------------
    missing = 0
    for relative in frame["image_path"].astype(str):
        if not (root / relative).exists():
            missing += 1
    report["checks"]["missing_images"] = missing
    if missing:
        report["errors"].append(f"{missing} referenced image files are missing")

    # -- 9. preserved checkpoints -----------------------------------------
    found: list[str] = []
    for pattern in PRESERVED_CHECKPOINT_GLOBS:
        for path in root.glob(pattern):
            found.append(str(path.relative_to(root)).replace("\\", "/"))
    report["checks"]["preserved_checkpoints"] = len(found)
    report["checks"]["preserved_checkpoint_paths"] = sorted(found)
    if len(found) < 12:
        report["errors"].append(
            f"only {len(found)} of the 12 preserved V1/V2/V3 checkpoints were found"
        )

    report["ok"] = not report["errors"]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the integrity of the audited dataset manifest."
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help="Path to the audited manifest CSV, relative to the project root.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of human-readable text.",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path

    report = verify(manifest_path, ROOT)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("=" * 78)
        print("AUDITED MANIFEST INTEGRITY")
        print("=" * 78)
        print(f"  manifest : {report['manifest']}")
        for key, value in report["checks"].items():
            if key == "preserved_checkpoint_paths":
                continue
            print(f"  {key:<34} {value}")
        print()
        for warning in report["warnings"]:
            print(f"  WARNING: {warning}")
        for error in report["errors"]:
            print(f"  ERROR  : {error}")
        print()
        print("  RESULT: " + ("PASS" if report["ok"] else "FAIL"))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
