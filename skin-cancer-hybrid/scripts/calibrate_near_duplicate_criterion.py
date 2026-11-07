"""Calibrate and validate the new near-duplicate criterion on real data.

This is the evidence script behind the production criterion.  It measures the
criterion's behaviour on the real dataset rather than on synthetic inputs:

**Positive controls** - the 9 pairs that the final pre-training audit's human
ground truth marks as DUPLICATE.  Every one of them must be caught.

**Negative controls** - the 70 pairs the same ground truth marks as DIFFERENT.
These are the hard ones: many of them are same-class pairs whose dermoscopy
frames share a similar border, a similar background and a similar colour
profile, so a criterion that only looks at global appearance will call them
duplicates.

**Confirmed pair** - ``ISIC_0027027 | ISIC_0029036`` is the cross-split
duplicate that the audit found and that the corrected manifest resolves.  It
must be caught.

The script reports the confusion matrix, precision, recall and the false
positives and false negatives individually, and it measures the *old*
criterion (256-bit dHash, Hamming distance <= 4) on the same pairs so the
regression is quantified rather than asserted.

Writes ``reports/NEAR_DUPLICATE_CRITERION_CALIBRATION.json`` and a Markdown
summary next to it.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

#: The project root, resolved from this script's own location so the script
#: runs unchanged on any checkout.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.duplicate_detection import (  # noqa: E402
    DenseMatchConfig,
    dense_match_scores,
    load_flattened_gray,
)
from data.deduplication import compute_perceptual_hash, hamming_distance  # noqa: E402

cv2.setNumThreads(1)

BASE = ROOT / "reports" / "dataset_inspection"
MANIFEST = BASE / "master_dataset_manifest_split.csv"
#: The human visual ground truth, tracked with the repository.  It is the
#: result of a person judging side-by-side renderings, so it is copied in
#: verbatim and never edited.
GROUND_TRUTH = ROOT / "reports" / "audit_evidence" / "human_visual_ground_truth.json"
OUT_JSON = ROOT / "reports" / "NEAR_DUPLICATE_CRITERION_CALIBRATION.json"
OUT_MD = ROOT / "reports" / "NEAR_DUPLICATE_CRITERION_CALIBRATION.md"

CONFIRMED_PAIR = "ISIC_0027027|ISIC_0029036"
LEGACY_MAX_DISTANCE = 4


def legacy_dhash_distance(path_a: Path, path_b: Path) -> int | None:
    """The distance under the criterion that was in production before."""
    hash_a = compute_perceptual_hash(path_a, 16)
    hash_b = compute_perceptual_hash(path_b, 16)
    if hash_a is None or hash_b is None:
        return None
    return int(hamming_distance(hash_a, hash_b))


def main() -> int:
    manifest = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    path_of = dict(zip(manifest["image_id"], manifest["image_path"]))
    split_of = dict(zip(manifest["image_id"], manifest["split"]))
    label_of = dict(zip(manifest["image_id"], manifest["canonical_label"]))

    truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
    config = DenseMatchConfig()

    # Flatten each image once - the criterion is quadratic in pairs, so the
    # per-image work must not be repeated.
    flat_cache: dict[str, np.ndarray | None] = {}

    def flat(image_id: str) -> np.ndarray | None:
        if image_id not in flat_cache:
            flat_cache[image_id] = load_flattened_gray(ROOT / path_of[image_id], config)
        return flat_cache[image_id]

    rows: list[dict] = []
    for pair_key, label in sorted(truth.items()):
        id_a, id_b = pair_key.split("|")
        if id_a not in path_of or id_b not in path_of:
            continue

        flat_a, flat_b = flat(id_a), flat(id_b)
        if flat_a is None or flat_b is None:
            rows.append(
                {
                    "pair": pair_key,
                    "human": label,
                    "evaluated": False,
                    "note": "image could not be read",
                }
            )
            continue

        scores = dense_match_scores(flat_a, flat_b, config)
        consistency = float(scores["location_consistency"])
        ncc = float(scores["patch_ncc_median"])
        is_duplicate = (
            consistency >= config.duplicate_consistency and ncc >= config.min_patch_ncc
        )

        legacy_distance = legacy_dhash_distance(
            ROOT / path_of[id_a], ROOT / path_of[id_b]
        )
        legacy_duplicate = (
            legacy_distance is not None and legacy_distance <= LEGACY_MAX_DISTANCE
        )

        rows.append(
            {
                "pair": pair_key,
                "human": label,
                "evaluated": True,
                "a": id_a,
                "b": id_b,
                "a_split": split_of[id_a],
                "b_split": split_of[id_b],
                "a_label": label_of[id_a],
                "b_label": label_of[id_b],
                "same_class": label_of[id_a] == label_of[id_b],
                "location_consistency": consistency,
                "patch_ncc_median": ncc,
                "patch_ncc_p90": scores["patch_ncc_p90"],
                "displacement_spread_px": scores["displacement_spread_px"],
                "new_criterion_says_duplicate": bool(is_duplicate),
                "legacy_dhash_distance": legacy_distance,
                "legacy_criterion_says_duplicate": bool(legacy_duplicate),
            }
        )

    def confusion(predicate) -> dict:
        tp = fp = tn = fn = 0
        for row in rows:
            if not row.get("evaluated"):
                continue
            human_dup = row["human"] == "DUPLICATE"
            predicted = predicate(row)
            if human_dup and predicted:
                tp += 1
            elif human_dup and not predicted:
                fn += 1
            elif not human_dup and predicted:
                fp += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    def new_predicate(row: dict) -> bool:
        return bool(row["new_criterion_says_duplicate"])

    def legacy_predicate(row: dict) -> bool:
        return bool(row["legacy_criterion_says_duplicate"])

    new_confusion = confusion(new_predicate)
    legacy_confusion = confusion(legacy_predicate)

    duplicates = [r for r in rows if r.get("evaluated") and r["human"] == "DUPLICATE"]
    different = [r for r in rows if r.get("evaluated") and r["human"] == "DIFFERENT"]

    def range_of(subset: list[dict], key: str) -> dict:
        values = [float(r[key]) for r in subset]
        if not values:
            return {"min": None, "max": None}
        return {
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "median": round(float(np.median(values)), 4),
        }

    false_positives = [
        {
            "pair": r["pair"],
            "a": r["a"],
            "b": r["b"],
            "labels": f"{r['a_label']}/{r['b_label']}",
            "same_class": r["same_class"],
            "location_consistency": r["location_consistency"],
            "patch_ncc_median": r["patch_ncc_median"],
        }
        for r in rows
        if r.get("evaluated")
        and r["human"] == "DIFFERENT"
        and r["new_criterion_says_duplicate"]
    ]
    false_negatives = [
        {
            "pair": r["pair"],
            "a": r["a"],
            "b": r["b"],
            "location_consistency": r["location_consistency"],
            "patch_ncc_median": r["patch_ncc_median"],
        }
        for r in rows
        if r.get("evaluated")
        and r["human"] == "DUPLICATE"
        and not r["new_criterion_says_duplicate"]
    ]

    confirmed = next((r for r in rows if r["pair"] == CONFIRMED_PAIR), None)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "criterion": {
            "name": "dense flat-fielded patch matching",
            "discriminator": "location consistency",
            "duplicate_consistency_threshold": config.duplicate_consistency,
            "min_patch_ncc": config.min_patch_ncc,
            "consistency_radius_px": config.consistency_radius_px,
            "work_size": config.work_size,
            "patch_size": config.patch_size,
            "stride": config.stride,
            "flatten_sigma": config.flatten_sigma,
        },
        "control_population": {
            "human_labelled_pairs": len(rows),
            "duplicate_controls": len(duplicates),
            "different_controls": len(different),
            "same_class_negative_controls": sum(1 for r in different if r["same_class"]),
            "source": "final pre-training audit human ground truth",
        },
        "separation": {
            "duplicates_location_consistency": range_of(duplicates, "location_consistency"),
            "differents_location_consistency": range_of(different, "location_consistency"),
            "duplicates_patch_ncc_median": range_of(duplicates, "patch_ncc_median"),
            "differents_patch_ncc_median": range_of(different, "patch_ncc_median"),
        },
        "new_criterion": new_confusion,
        "legacy_criterion_dhash256_distance_le_4": legacy_confusion,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "confirmed_pair": confirmed,
        "confirmed_pair_caught": bool(
            confirmed and confirmed.get("new_criterion_says_duplicate")
        ),
        "confirmed_pair_missed_by_legacy": bool(
            confirmed and not confirmed.get("legacy_criterion_says_duplicate")
        ),
        "per_pair": rows,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # -- Markdown summary ----------------------------------------------------
    lines = [
        "# Near-duplicate criterion - calibration and validation",
        "",
        f"Generated {report['generated_utc']}.",
        "",
        "## The criterion",
        "",
        "Dense flat-fielded patch matching.  Each image is centre-cropped, "
        f"resized to {config.work_size}x{config.work_size}, illumination-flattened "
        f"(sigma {config.flatten_sigma}) and cut into {config.patch_size}px "
        f"patches with stride {config.stride}.  Every patch of A is matched "
        "against the whole of B by normalised cross correlation.",
        "",
        "The discriminator is the **location consistency**: the fraction of "
        f"patches whose best match lies within {config.consistency_radius_px} px "
        "of the consensus displacement.  A pair is a near-duplicate when "
        f"location consistency >= {config.duplicate_consistency} **and** the "
        f"median patch NCC >= {config.min_patch_ncc}.",
        "",
        "## Control population",
        "",
        f"* {len(duplicates)} positive controls (human-labelled DUPLICATE)",
        f"* {len(different)} negative controls (human-labelled DIFFERENT), of "
        f"which {sum(1 for r in different if r['same_class'])} are same-class",
        "",
        "## Separation of the two classes",
        "",
        "| Class | location consistency min | median | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, key in (
        ("DUPLICATE", "duplicates_location_consistency"),
        ("DIFFERENT", "differents_location_consistency"),
    ):
        entry = report["separation"][key]
        lines.append(
            f"| {name} | {entry['min']} | {entry['median']} | {entry['max']} |"
        )
    lines += [
        "",
        "## Confusion matrix on the control population",
        "",
        "| Criterion | tp | fp | tn | fn | precision | recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in (
        ("dense flat-fielded patch matching (new)", new_confusion),
        ("256-bit dHash, Hamming <= 4 (legacy)", legacy_confusion),
    ):
        lines.append(
            f"| {name} | {entry['tp']} | {entry['fp']} | {entry['tn']} | "
            f"{entry['fn']} | {entry['precision']} | {entry['recall']} | "
            f"{entry['f1']} |"
        )
    lines += [
        "",
        "## False positives (new criterion)",
        "",
    ]
    if false_positives:
        lines += ["| Pair | Labels | Same class | Location consistency | Patch NCC |",
                  "| --- | --- | --- | ---: | ---: |"]
        for entry in false_positives:
            lines.append(
                f"| {entry['pair']} | {entry['labels']} | {entry['same_class']} | "
                f"{entry['location_consistency']} | {entry['patch_ncc_median']} |"
            )
    else:
        lines.append("None.")
    lines += ["", "## False negatives (new criterion)", ""]
    if false_negatives:
        lines += ["| Pair | Location consistency | Patch NCC |", "| --- | ---: | ---: |"]
        for entry in false_negatives:
            lines.append(
                f"| {entry['pair']} | {entry['location_consistency']} | "
                f"{entry['patch_ncc_median']} |"
            )
    else:
        lines.append("None.")
    lines += [
        "",
        "## The confirmed cross-split duplicate",
        "",
    ]
    if confirmed:
        lines += [
            f"* pair: `{confirmed['pair']}` ({confirmed['a_split']} vs "
            f"{confirmed['b_split']}, labels {confirmed['a_label']}/"
            f"{confirmed['b_label']})",
            f"* location consistency: **{confirmed['location_consistency']}** "
            f"(threshold {config.duplicate_consistency})",
            f"* median patch NCC: {confirmed['patch_ncc_median']}",
            f"* caught by the new criterion: "
            f"**{'yes' if report['confirmed_pair_caught'] else 'no'}**",
            f"* caught by the legacy dHash criterion: "
            f"**{'yes' if confirmed.get('legacy_criterion_says_duplicate') else 'no'}** "
            f"(dHash-256 distance {confirmed.get('legacy_dhash_distance')}, "
            f"threshold {LEGACY_MAX_DISTANCE})",
        ]
    lines += [
        "",
        "## Limitations",
        "",
        "* The criterion is quadratic in the number of candidate pairs.  It is a "
        "  **verification** stage: a cheap pre-filter proposes candidates and "
        "  this criterion decides them.  A pair the pre-filter never proposes "
        "  is never checked, so the pre-filter's recall is part of the "
        "  criterion's recall.",
        "* The criterion is **reported**, never acted on automatically.  Removing "
        "  a record from an experiment is an explicit, separately audited "
        "  decision.",
        "* It needs OpenCV.  Without it the module reports 'not evaluated' "
        "  rather than silently calling a pair distinct.",
        "* A duplicate re-shot under a very different illumination *and* framing "
        "  could fall outside the patch grid's tolerance.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "new_criterion": new_confusion,
        "legacy_criterion": legacy_confusion,
        "false_positives": len(false_positives),
        "false_negatives": len(false_negatives),
        "confirmed_pair_caught": report["confirmed_pair_caught"],
        "confirmed_pair_missed_by_legacy": report["confirmed_pair_missed_by_legacy"],
        "separation": report["separation"],
    }, indent=2))
    print(f"\nWROTE {OUT_JSON}")
    print(f"WROTE {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
