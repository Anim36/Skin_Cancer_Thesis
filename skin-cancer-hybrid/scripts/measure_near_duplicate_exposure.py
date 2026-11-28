"""Re-measure the near-duplicate exposure of the test split.

Every figure the final evaluation report quotes about perceptual
near-duplicates is recomputed here from the artefacts on disk, so the report's
numbers can be regenerated and checked independently.

Inputs (read-only)
------------------
``reports/dataset_inspection/perceptual_hash_candidates.csv``
    The comprehensive candidate list: one row per candidate pair, carrying the
    perceptual-Hamming distance and the ``sha256`` of both endpoints.
``reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv``
    The audited manifest, carrying ``sha256``, ``split`` and
    ``canonical_label`` for every row.

Definitions
-----------
candidate pair
    One row of the candidate list.
in the manifest
    Both endpoints resolve to a manifest row by ``sha256``.
cross-split pair
    The two endpoints sit in different partitions.
exposed test row
    A test row whose perceptual partner sits in ``train`` or ``validation``.
tier / cumulative
    The partner's distance is exactly / at most the stated distance.

Outputs
-------
A table to stdout, one row per distance tier.

Usage
-----
``python scripts/measure_near_duplicate_exposure.py``
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
CANDIDATES = ROOT / "reports" / "dataset_inspection" / "perceptual_hash_candidates.csv"


def main() -> int:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))

    label = {row["sha256"]: row["canonical_label"] for row in manifest}
    split = {row["sha256"]: row["split"] for row in manifest}
    lesion = {row["sha256"]: row["lesion_id"] for row in manifest}

    test_rows = sum(1 for row in manifest if row["split"] == "test")

    tier: dict[int, dict[str, object]] = defaultdict(
        lambda: {"pairs": 0, "both": 0, "cross": 0, "exposed": set()}
    )
    nv_nv_pairs: list[tuple[str, str]] = []

    with CANDIDATES.open(encoding="utf-8", newline="") as handle:
        for candidate in csv.DictReader(handle):
            distance = int(candidate["phash_distance"])
            sha_a = candidate["sha256_a"]
            sha_b = candidate["sha256_b"]

            tier[distance]["pairs"] += 1
            if sha_a not in label or sha_b not in label:
                continue

            tier[distance]["both"] += 1
            if split[sha_a] != split[sha_b]:
                tier[distance]["cross"] += 1

            for here, there in ((sha_a, sha_b), (sha_b, sha_a)):
                if split[here] == "test" and split[there] in {"train", "validation"}:
                    tier[distance]["exposed"].add(here)

            if label[sha_a] == "NV" and label[sha_b] == "NV":
                nv_nv_pairs.append((sha_a, sha_b))

    print("=" * 78)
    print("NEAR-DUPLICATE EXPOSURE OF THE TEST SPLIT")
    print("=" * 78)
    print(f"manifest rows              : {len(manifest)}")
    print(f"test rows                  : {test_rows}")
    print(f"candidate pairs (all tiers): {sum(int(info['pairs']) for info in tier.values())}")
    print()
    print(
        f"{'dist':>5} {'cand pairs':>12} {'both in manifest':>18} {'cross-split':>12} "
        f"{'tier exposed':>13} {'cum exposed':>12} {'cum %':>8}"
    )

    cumulative: set[str] = set()
    for distance in sorted(tier):
        info = tier[distance]
        cumulative |= info["exposed"]  # type: ignore[operator]
        print(
            f"{distance:>5} {info['pairs']:>12} {info['both']:>18} {info['cross']:>12} "
            f"{len(info['exposed']):>13} {len(cumulative):>12} "
            f"{100.0 * len(cumulative) / test_rows:>7.2f} %"
        )
    print()

    composition = Counter(label[sha] for sha in cumulative)
    print("class composition of the exposed test rows:")
    for name, count in sorted(composition.items(), key=lambda item: -item[1]):
        print(f"  {name:<6} {count:>5}  ({100.0 * count / len(cumulative):>5.1f} %)")
    print(f"  total  {len(cumulative):>5}")
    print()

    # -- the NV<->NV pair scopes ------------------------------------------
    deduped: set[tuple[str, str]] = set()
    unique_nv_nv: list[tuple[str, str]] = []
    for sha_a, sha_b in nv_nv_pairs:
        key = tuple(sorted((sha_a, sha_b)))
        if key in deduped:
            continue
        deduped.add(key)
        unique_nv_nv.append((sha_a, sha_b))

    touching_test = [
        (sha_a, sha_b)
        for sha_a, sha_b in unique_nv_nv
        if split[sha_a] == "test" or split[sha_b] == "test"
    ]
    test_vs_trainval = [
        (sha_a, sha_b)
        for sha_a, sha_b in unique_nv_nv
        if (split[sha_a] == "test" and split[sha_b] in {"train", "validation"})
        or (split[sha_b] == "test" and split[sha_a] in {"train", "validation"})
    ]
    shared_lesion = [
        (sha_a, sha_b)
        for sha_a, sha_b in unique_nv_nv
        if lesion[sha_a] == lesion[sha_b]
    ]

    print("NV<->NV pair scopes (distance <= 6, deduplicated):")
    print(f"  manifest-internal NV<->NV pairs                 : {len(unique_nv_nv)}")
    print(f"    of which a test row is one endpoint            : {len(touching_test)}")
    print(f"    of which the test row meets train/validation   : {len(test_vs_trainval)}")
    print(f"    of which both endpoints share a lesion id      : {len(shared_lesion)}")
    print(f"    of which the lesion ids differ                 : "
          f"{len(unique_nv_nv) - len(shared_lesion)}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
