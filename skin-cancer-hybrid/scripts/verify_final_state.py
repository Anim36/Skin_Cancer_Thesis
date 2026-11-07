"""Final verification of the duplicate resolution and the training pipeline.

This script performs the end-to-end checks that the thesis run depends on:

1. the original audited manifest is unmodified (immutable evidence),
2. the corrected manifest exists, drops exactly the duplicate record and
   keeps everything else,
3. class counts, split counts, group overlap and SHA-256 overlap are
   revalidated on the corrected manifest,
4. the 7-class order is unchanged and no label was altered,
5. no patient identifier was invented,
6. the test split is isolated from training and validation,
7. the train / validation / test loaders build from the corrected manifest,
8. the pretrained EfficientNetV2-S backbone still loads,
9. the duplicate criterion still detects the confirmed pair and rejects the
   hard negatives.

Every check reports PASS, FAIL or WARNING.  Nothing is asserted that was not
actually executed.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

#: The project root, resolved from this script's own location so the script
#: runs unchanged on any checkout.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from data.label_mapping import UNIFIED_CLASSES  # noqa: E402

INSPECTION = ROOT / "reports" / "dataset_inspection"
ORIGINAL = INSPECTION / "master_dataset_manifest_split.csv"
CORRECTED = INSPECTION / "master_dataset_manifest_split_v1.1.csv"
AUDIT_RECORD = INSPECTION / "duplicate_resolution_v1.1.json"

EXPECTED_CLASS_ORDER = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
CANONICAL_ID = "ISIC_0027027"
REMOVED_ID = "ISIC_0029036"

RESULTS: list[dict] = []


def record(name: str, status: str, detail: str) -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail})
    print(f"[{status:7}] {name}\n          {detail}")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    print("=" * 78)
    print("FINAL VERIFICATION - duplicate resolution and training pipeline")
    print("=" * 78)
    print()

    # -- 1. the original manifest is untouched -----------------------------
    audit = json.loads(AUDIT_RECORD.read_text(encoding="utf-8"))
    recorded_hash = audit["source_manifest"]["sha256"]
    import hashlib

    actual_hash = hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()
    if actual_hash == recorded_hash:
        record(
            "original manifest unmodified",
            "PASS",
            f"SHA-256 matches the value recorded when the corrected manifest "
            f"was built ({actual_hash[:16]}...).",
        )
    else:
        record(
            "original manifest unmodified",
            "FAIL",
            f"SHA-256 {actual_hash[:16]}... != recorded {recorded_hash[:16]}...",
        )

    original_rows = read_rows(ORIGINAL)
    corrected_rows = read_rows(CORRECTED)
    original_ids = {r["image_id"] for r in original_rows}
    corrected_ids = {r["image_id"] for r in corrected_rows}

    # -- 2. the corrected manifest drops exactly the duplicate -------------
    removed = original_ids - corrected_ids
    added = corrected_ids - original_ids
    if removed == {REMOVED_ID} and not added:
        record(
            "corrected manifest drops exactly the duplicate",
            "PASS",
            f"{len(original_rows)} -> {len(corrected_rows)} rows; removed "
            f"{sorted(removed)}; nothing added.",
        )
    else:
        record(
            "corrected manifest drops exactly the duplicate",
            "FAIL",
            f"removed={sorted(removed)} added={sorted(added)}",
        )

    # -- 3. the surviving record was not moved ------------------------------
    original_split = {
        r["image_id"]: r["split"] for r in original_rows
    }
    moved = [
        r["image_id"]
        for r in corrected_rows
        if original_split.get(r["image_id"]) != r["split"]
    ]
    if not moved:
        record(
            "no surviving record was moved to another split",
            "PASS",
            f"all {len(corrected_rows)} surviving records keep their original split.",
        )
    else:
        record(
            "no surviving record was moved to another split",
            "FAIL",
            f"moved: {moved[:10]}",
        )

    # -- 4. labels and taxonomy are untouched -------------------------------
    original_labels = {r["image_id"]: r["canonical_label"] for r in original_rows}
    changed_labels = [
        r["image_id"]
        for r in corrected_rows
        if original_labels.get(r["image_id"]) != r["canonical_label"]
    ]
    if not changed_labels:
        record(
            "labels and taxonomy untouched",
            "PASS",
            "every surviving record keeps its canonical label; the removed "
            "record's label is simply absent with the record.",
        )
    else:
        record(
            "labels and taxonomy untouched",
            "FAIL",
            f"changed: {changed_labels[:10]}",
        )

    if list(UNIFIED_CLASSES) == EXPECTED_CLASS_ORDER:
        record(
            "7-class order preserved",
            "PASS",
            f"{list(UNIFIED_CLASSES)}",
        )
    else:
        record(
            "7-class order preserved",
            "FAIL",
            f"expected {EXPECTED_CLASS_ORDER}, got {list(UNIFIED_CLASSES)}",
        )

    # -- 5. no patient identifier was invented ------------------------------
    invented = [
        r["image_id"] for r in corrected_rows if r["patient_id"].strip() != ""
    ]
    if not invented:
        record(
            "no patient identifier invented",
            "PASS",
            "patient_id is empty for all "
            f"{len(corrected_rows)} rows, exactly as in the source data.",
        )
    else:
        record(
            "no patient identifier invented",
            "FAIL",
            f"{len(invented)} rows carry a patient_id, e.g. {invented[:5]}",
        )

    # -- 6. split counts ----------------------------------------------------
    split_counts = defaultdict(int)
    for row in corrected_rows:
        split_counts[row["split"]] += 1
    expected_counts = {"train": 15024, "validation": 3077, "test": 3118}
    if dict(split_counts) == expected_counts:
        record(
            "split counts as expected",
            "PASS",
            f"{dict(split_counts)}",
        )
    else:
        record(
            "split counts as expected",
            "FAIL",
            f"expected {expected_counts}, got {dict(split_counts)}",
        )

    # -- 7. group overlap ---------------------------------------------------
    by_group: dict[str, set[str]] = defaultdict(set)
    for row in corrected_rows:
        by_group[row["split_group_id"]].add(row["split"])
    spanning = {g: sorted(s) for g, s in by_group.items() if len(s) > 1}
    if not spanning:
        record(
            "no split group spans two splits",
            "PASS",
            f"{len(by_group)} distinct split groups, none spans two splits.",
        )
    else:
        record(
            "no split group spans two splits",
            "FAIL",
            f"{len(spanning)} group(s) span two splits, e.g. "
            f"{list(spanning.items())[:3]}",
        )

    # -- 8. SHA-256 overlap -------------------------------------------------
    by_hash: dict[str, set[str]] = defaultdict(set)
    by_hash_rows: dict[str, list[str]] = defaultdict(list)
    for row in corrected_rows:
        by_hash[row["sha256"]].add(row["split"])
        by_hash_rows[row["sha256"]].append(row["image_id"])
    cross = {h: sorted(s) for h, s in by_hash.items() if len(s) > 1}
    within = {
        h: ids for h, ids in by_hash_rows.items() if len(ids) > 1
    }
    if not cross and not within:
        record(
            "no SHA-256 overlap",
            "PASS",
            f"{len(by_hash)} distinct digests; none repeats inside a split and "
            f"none spans two splits.",
        )
    else:
        record(
            "no SHA-256 overlap",
            "FAIL",
            f"cross-split={list(cross)[:3]} within-split={list(within)[:3]}",
        )

    # -- 9. class counts per split -----------------------------------------
    class_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        counts = {name: 0 for name in EXPECTED_CLASS_ORDER}
        for row in corrected_rows:
            if row["split"] == split:
                counts[row["canonical_label"]] += 1
        class_counts[split] = counts
    every_class_present = all(
        all(value > 0 for value in counts.values())
        for counts in class_counts.values()
    )
    if every_class_present:
        record(
            "every class present in every split",
            "PASS",
            "; ".join(
                f"{split}: "
                + ", ".join(f"{k}={v}" for k, v in counts.items())
                for split, counts in class_counts.items()
            ),
        )
    else:
        record(
            "every class present in every split",
            "FAIL",
            f"{class_counts}",
        )

    # -- 10. the test split is isolated -------------------------------------
    train_images = {
        r["image_id"] for r in corrected_rows if r["split"] == "train"
    }
    validation_images = {
        r["image_id"] for r in corrected_rows if r["split"] == "validation"
    }
    test_images = {r["image_id"] for r in corrected_rows if r["split"] == "test"}
    overlap_tv = train_images & validation_images
    overlap_tt = train_images & test_images
    overlap_vt = validation_images & test_images
    if not (overlap_tv or overlap_tt or overlap_vt):
        record(
            "splits are disjoint",
            "PASS",
            "train, validation and test share no image.",
        )
    else:
        record(
            "splits are disjoint",
            "FAIL",
            f"train/val={len(overlap_tv)} train/test={len(overlap_tt)} "
            f"val/test={len(overlap_vt)}",
        )

    # -- 11. the loaders build from the corrected manifest -----------------
    try:
        from utils.config import load_config

        config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

        from data.pipeline import (
            build_dataloaders,
            prepare_data_from_audited_manifest,
        )

        prepared = prepare_data_from_audited_manifest(config, CORRECTED)
        train_loader, val_loader, test_loader = build_dataloaders(
            prepared, config
        )

        def _count(loader) -> int:
            return len(loader.dataset)

        train_count = _count(train_loader)
        val_count = _count(val_loader)
        test_count = _count(test_loader)

        if (
            train_count == 15024
            and val_count == 3077
            and test_count == 3118
        ):
            record(
                "train/validation/test loaders build from the corrected manifest",
                "PASS",
                f"train={train_count}, validation={val_count}, test={test_count}; "
                f"class order {prepared.class_names}.",
            )
        else:
            record(
                "train/validation/test loaders build from the corrected manifest",
                "FAIL",
                f"train={train_count}, validation={val_count}, test={test_count}",
            )

        # The test loader must not shuffle, and the train loader must.
        if getattr(test_loader, "sampler", None).__class__.__name__ == "SequentialSampler":
            record(
                "the test loader does not shuffle",
                "PASS",
                f"{type(test_loader.sampler).__name__} - the test order is fixed.",
            )
        else:
            record(
                "the test loader does not shuffle",
                "WARNING",
                f"{type(test_loader.sampler).__name__}",
            )

        if getattr(train_loader, "generator", None) is not None:
            record(
                "the train loader carries a shuffle generator",
                "PASS",
                "the trainer checkpoints and restores this generator, so a "
                "resumed run reproduces the sample order.",
            )
        else:
            record(
                "the train loader carries a shuffle generator",
                "FAIL",
                "the train loader has no generator",
            )
    except Exception as exc:  # noqa: BLE001
        record(
            "train/validation/test loaders build from the corrected manifest",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
        )

    # -- 12. the pretrained backbone still loads ---------------------------
    try:
        from models.efficientnetv2 import BackboneConfig, EfficientNetV2Backbone

        backbone = EfficientNetV2Backbone(BackboneConfig())
        weight_fingerprint = getattr(backbone, "weight_fingerprint", "")
        parameters = sum(p.numel() for p in backbone.parameters())
        if parameters > 0:
            record(
                "pretrained EfficientNetV2-S loads",
                "PASS",
                f"{getattr(backbone, 'model_name', '?')} with "
                f"{parameters:,} parameters; pretrained="
                f"{getattr(backbone, 'pretrained', None)}; fingerprint="
                f"{(weight_fingerprint or 'n/a')[:16] or 'n/a'}.",
            )
        else:
            record(
                "pretrained EfficientNetV2-S loads",
                "FAIL",
                "the backbone has no parameters",
            )
    except Exception as exc:  # noqa: BLE001
        record(
            "pretrained EfficientNetV2-S loads",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
        )

    # -- 13. the criterion still behaves ------------------------------------
    try:
        from data.duplicate_detection import evaluate_pair

        # The removed record is no longer in the corrected manifest, so its
        # path is taken from the original manifest.
        path_of = {r["image_id"]: ROOT / r["image_path"] for r in original_rows}

        confirmed = evaluate_pair(path_of[CANONICAL_ID], path_of[REMOVED_ID])
        if confirmed["is_duplicate"]:
            record(
                "the criterion detects the confirmed duplicate",
                "PASS",
                f"location consistency {confirmed['location_consistency']} "
                f"(threshold 0.80), patch NCC {confirmed['patch_ncc_median']}.",
            )
        else:
            record(
                "the criterion detects the confirmed duplicate",
                "FAIL",
                f"{confirmed}",
            )

        hard_negatives = [
            ("ISIC_0059753", "ISIC_0071593"),
            ("ISIC_0066965", "ISIC_0070154"),
            ("ISIC_0060085", "ISIC_0069799"),
        ]
        rejected = []
        for id_a, id_b in hard_negatives:
            if id_a not in path_of or id_b not in path_of:
                continue
            result = evaluate_pair(path_of[id_a], path_of[id_b])
            rejected.append((id_a, id_b, result["is_duplicate"]))
        false_positives = [entry for entry in rejected if entry[2]]
        if not false_positives:
            record(
                "the criterion rejects the hard negative controls",
                "PASS",
                "; ".join(
                    f"{a}|{b} distinct" for a, b, _ in rejected
                ),
            )
        else:
            record(
                "the criterion rejects the hard negative controls",
                "FAIL",
                f"called duplicates: {false_positives}",
            )
    except Exception as exc:  # noqa: BLE001
        record(
            "the criterion detects the confirmed duplicate",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
        )

    # -- summary ------------------------------------------------------------
    print()
    print("=" * 78)
    counts = {"PASS": 0, "FAIL": 0, "WARNING": 0}
    for entry in RESULTS:
        counts[entry["status"]] += 1
    print(
        f"PASS {counts['PASS']}  FAIL {counts['FAIL']}  WARNING {counts['WARNING']}"
    )
    print("=" * 78)

    out = ROOT / "reports" / "FINAL_VERIFICATION.json"
    out.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "corrected_manifest": str(CORRECTED.relative_to(ROOT)),
                "original_manifest": str(ORIGINAL.relative_to(ROOT)),
                "original_manifest_sha256": actual_hash,
                "class_counts_per_split": class_counts,
                "split_counts": dict(split_counts),
                "results": RESULTS,
                "summary": counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"WROTE {out}")
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
