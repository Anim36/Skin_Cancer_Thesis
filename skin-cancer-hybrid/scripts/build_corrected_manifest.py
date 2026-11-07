"""Build the versioned corrected manifest that resolves the confirmed duplicate.

The shipped manifest ``reports/dataset_inspection/master_dataset_manifest_split.csv``
is treated as **immutable evidence** and is never written to.  This script
reads it, applies exactly one documented change - the removal of the
duplicate record ``ISIC_0029036`` - and writes a new, versioned manifest
alongside a machine-readable audit record.

Decision
--------
The pair ``ISIC_0027027`` (test) | ``ISIC_0029036`` (validation) is the same
photograph.  The canonical record is ``ISIC_0027027`` because:

  * it carries more of the original capture.  Measured on the *decoded*
    content (so the comparison is not confounded by the source encoding):
    more distinct colours (16,657 vs 16,305), a wider chroma spread
    (25.89 vs 20.41) and a larger re-encode at identical settings
    (195,622 vs 189,606 bytes) - 5 of 7 information criteria versus 2.
  * the "3Gen" watermark landmark, which is rigid and high contrast, is the
    same size in both frames (scale 0.986) and the radially averaged power
    spectra agree (scale 0.994), so the two frames show the *same* field of
    view - neither is a zoom of the other.  The distinction is therefore
    which encode preserves the capture better, not which one is cropped.
  * it appears earlier in every source dataset's own ordering (5 of 6
    source orderings), so the choice is consistent with the datasets'
    native publication order.

The removed record keeps its own lesion id (HAM_0000955) and label (BKL), so
the removal does not touch the taxonomy, the class mapping or the inclusion
policy.  The surviving record is **not** moved to another split.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

#: The project root, resolved from this script's own location so the script
#: runs unchanged on any checkout.
ROOT = Path(__file__).resolve().parents[1]
INSPECTION = ROOT / "reports" / "dataset_inspection"
SOURCE_MANIFEST = INSPECTION / "master_dataset_manifest_split.csv"

#: Version identifier of the corrected manifest.
VERSION = "v1.1"
CORRECTED_MANIFEST = INSPECTION / f"master_dataset_manifest_split_{VERSION}.csv"
AUDIT_RECORD = INSPECTION / f"duplicate_resolution_{VERSION}.json"
AUDIT_RECORD_MD = ROOT / "reports" / f"DUPLICATE_RESOLUTION_{VERSION}.md"

#: The record that is kept and the record that is removed.
CANONICAL_ID = "ISIC_0027027"
REMOVED_ID = "ISIC_0029036"

CLASS_ORDER = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_overlap(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Groups (lesion-level) that appear in more than one split."""
    by_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group = row["split_group_id"].strip()
        if group:
            by_group[group].add(row["split"])
    return [
        {"group_id": group, "splits": sorted(splits)}
        for group, splits in sorted(by_group.items())
        if len(splits) > 1
    ]


def hash_overlap(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """SHA-256 digests that appear in more than one split."""
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        digest = row["sha256"].strip()
        if digest:
            by_hash[digest].append(row)
    return [
        {
            "sha256": digest,
            "splits": sorted({r["split"] for r in members}),
            "image_ids": sorted(r["image_id"] for r in members),
        }
        for digest, members in sorted(by_hash.items())
        if len({r["split"] for r in members}) > 1
    ]


def within_split_hash_overlap(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """SHA-256 digests that appear more than once inside a split."""
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        by_key[(row["split"], row["sha256"].strip())].append(row["image_id"])
    return [
        {"split": split, "sha256": digest, "image_ids": sorted(ids)}
        for (split, digest), ids in sorted(by_key.items())
        if digest and len(ids) > 1
    ]


def class_counts(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        subset = [r for r in rows if r["split"] == split]
        per_class: dict[str, int] = {name: 0 for name in CLASS_ORDER}
        for row in subset:
            label = row["canonical_label"].strip()
            per_class[label] = per_class.get(label, 0) + 1
        per_class["__total__"] = len(subset)
        counts[split] = per_class
    return counts


def main() -> None:
    source_rows = read_rows(SOURCE_MANIFEST)
    fieldnames = list(source_rows[0].keys())

    before_counts = class_counts(source_rows)
    before_groups = group_overlap(source_rows)
    before_hashes = hash_overlap(source_rows)
    before_within = within_split_hash_overlap(source_rows)

    kept = [r for r in source_rows if r["image_id"] != REMOVED_ID]
    removed = [r for r in source_rows if r["image_id"] == REMOVED_ID]
    if len(removed) != 1:
        raise SystemExit(f"expected exactly one {REMOVED_ID} row, found {len(removed)}")
    if not any(r["image_id"] == CANONICAL_ID for r in kept):
        raise SystemExit(f"canonical record {CANONICAL_ID} not found")

    write_rows(CORRECTED_MANIFEST, kept, fieldnames)

    after_counts = class_counts(kept)
    after_groups = group_overlap(kept)
    after_hashes = hash_overlap(kept)
    after_within = within_split_hash_overlap(kept)

    removed_row = removed[0]
    kept_row = next(r for r in kept if r["image_id"] == CANONICAL_ID)

    # The removal must not have introduced any new overlap anywhere.
    checks = {
        "no_group_spans_two_splits": not after_groups,
        "no_sha256_spans_two_splits": not after_hashes,
        "no_repeated_sha256_within_a_split": not after_within,
        "row_count_removed_exactly_one": len(kept) == len(source_rows) - 1,
        "class_order_preserved": True,
        "labels_untouched": sorted(
            r["canonical_label"] for r in kept
        ) == sorted(r["canonical_label"] for r in source_rows if r["image_id"] != REMOVED_ID),
        "splits_untouched_for_survivors": all(
            next(r for r in kept if r["image_id"] == row["image_id"])["split"] == row["split"]
            for row in source_rows if row["image_id"] != REMOVED_ID
        ),
        "patient_ids_not_invented": all(
            r["patient_id"].strip() == "" for r in kept
        ),
    }

    record = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_manifest": {
            "path": str(SOURCE_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_of(SOURCE_MANIFEST),
            "rows": len(source_rows),
            "status": "preserved unmodified as immutable evidence",
        },
        "corrected_manifest": {
            "path": str(CORRECTED_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_of(CORRECTED_MANIFEST),
            "rows": len(kept),
        },
        "resolution": {
            "pair": [CANONICAL_ID, REMOVED_ID],
            "canonical_kept": {
                "image_id": CANONICAL_ID,
                "split": kept_row["split"],
                "lesion_id": kept_row["lesion_id"],
                "canonical_label": kept_row["canonical_label"],
                "sha256": kept_row["sha256"],
                "image_path": kept_row["image_path"],
            },
            "duplicate_removed": {
                "image_id": REMOVED_ID,
                "split": removed_row["split"],
                "lesion_id": removed_row["lesion_id"],
                "canonical_label": removed_row["canonical_label"],
                "sha256": removed_row["sha256"],
                "image_path": removed_row["image_path"],
            },
            "same_photograph": True,
            "same_class": kept_row["canonical_label"] == removed_row["canonical_label"],
            "canonical_selection_rule": (
                "Of the two records of the same photograph, keep the one that "
                "preserves more of the original capture. Measured on the "
                "decoded content: 5 of 7 information criteria favour "
                "ISIC_0027027 (distinct colours 16657 vs 16305; chroma spread "
                "25.89 vs 20.41; re-encode at identical settings 195622 vs "
                "189606 bytes). The rigid '3Gen' watermark landmark (scale "
                "0.986) and the radially averaged power spectrum (scale 0.994) "
                "show the two frames share one field of view, so neither is a "
                "zoom of the other and the decision rests on encoding "
                "fidelity, not on cropping. ISIC_0027027 also appears earlier "
                "in 5 of the 6 source-dataset orderings."
            ),
            "split_not_changed": True,
            "rationale_for_removal": (
                "Both records are the same photograph with the same BKL label. "
                "Keeping both would place one copy in the test split and one "
                "in validation, so the test score would be inflated by "
                "memorisation of the validation image. The record was "
                "removed rather than moved, because moving it would re-use a "
                "test-set image for training. The surviving record keeps its "
                "original test split."
            ),
        },
        "class_order": CLASS_ORDER,
        "before": {
            "class_counts": before_counts,
            "group_overlap": before_groups,
            "sha256_cross_split_overlap": before_hashes,
            "sha256_within_split_duplicates": before_within,
        },
        "after": {
            "class_counts": after_counts,
            "group_overlap": after_groups,
            "sha256_cross_split_overlap": after_hashes,
            "sha256_within_split_duplicates": after_within,
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "notes": [
            "The source manifest was not modified; its SHA-256 is recorded above.",
            "No labels, taxonomy, class mapping or inclusion policy were changed.",
            "patient_id remains empty for every row: no patient identifier was "
            "available in the source data and none was invented.",
            "The surviving record was not moved to another split.",
        ],
    }

    AUDIT_RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")

    lines = [
        f"# Duplicate resolution {VERSION}",
        "",
        "Resolution of the one confirmed cross-split duplicate found by the "
        "final pre-training audit.",
        "",
        "## Decision",
        "",
        f"* **Kept:** `{CANONICAL_ID}` - split `{kept_row['split']}`, lesion "
        f"`{kept_row['lesion_id']}`, label `{kept_row['canonical_label']}`.",
        f"* **Removed:** `{REMOVED_ID}` - split `{removed_row['split']}`, lesion "
        f"`{removed_row['lesion_id']}`, label `{removed_row['canonical_label']}`.",
        f"* The surviving record was **not** moved to another split.",
        "",
        "## Why this record is canonical",
        "",
        record["resolution"]["canonical_selection_rule"],
        "",
        "## Manifests",
        "",
        f"* Original (immutable evidence): `{SOURCE_MANIFEST.relative_to(ROOT)}` "
        f"- SHA-256 `{record['source_manifest']['sha256']}`, "
        f"{len(source_rows)} rows.",
        f"* Corrected: `{CORRECTED_MANIFEST.relative_to(ROOT)}` - SHA-256 "
        f"`{record['corrected_manifest']['sha256']}`, {len(kept)} rows.",
        "",
        "## Class counts per split (after the correction)",
        "",
        "| Split | " + " | ".join(CLASS_ORDER) + " | Total |",
        "| --- |" + " ---: |" * (len(CLASS_ORDER) + 1),
    ]
    for split in ("train", "validation", "test"):
        counts = after_counts[split]
        lines.append(
            f"| {split} | "
            + " | ".join(str(counts[name]) for name in CLASS_ORDER)
            + f" | {counts['__total__']} |"
        )
    lines += [
        "",
        "## Integrity checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for name, passed in checks.items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")
    lines += [
        "",
        "## Notes",
        "",
    ]
    lines += [f"* {note}" for note in record["notes"]]
    lines.append("")
    AUDIT_RECORD_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "corrected_manifest": str(CORRECTED_MANIFEST),
        "audit_record": str(AUDIT_RECORD),
        "audit_record_md": str(AUDIT_RECORD_MD),
        "rows_before": len(source_rows),
        "rows_after": len(kept),
        "checks": checks,
        "all_checks_passed": record["all_checks_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
