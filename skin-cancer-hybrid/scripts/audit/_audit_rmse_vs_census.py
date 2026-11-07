"""Final numbers for the rewritten report: the RMSE metric vs the corrected verdict.

The census (`_audit_census_379.json`) is the reference verdict over all 379
cross-split candidates.  This script scores the RMSE metric against it, and
recomputes the hash statistics the report quotes.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import BASE, GROUND_TRUTH, ROOT, evidence_path, output_path  # noqa: E402

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
path_of = {r["image_id"]: r["image_path"] for r in manifest}
split_of = {r["image_id"]: r["split"] for r in manifest}

sweep = json.loads(evidence_path("_audit_sweep_verdict.json").read_text(encoding="utf-8"))
row_by_pair = {r["pair"]: r for r in sweep["rows"]}
census = json.loads(evidence_path("_audit_census_379.json").read_text(encoding="utf-8"))
cen = {r["pair"]: r for r in census["rows"]}
census_dupes = {p for p, r in cen.items() if r["verdict"] == "same photograph"}

print("=" * 100)
print("A. RMSE METRIC vs THE CORRECTED CENSUS (all 379 candidates)")
print("=" * 100)
BAR = 0.2547
fp = fn = tp = tn = 0
for pair, row in row_by_pair.items():
    rmse = row.get("normalised_rmse")
    if rmse is None or pair not in cen:
        continue
    call = rmse <= BAR
    truth = pair in census_dupes
    if call and truth:
        tp += 1
    elif call and not truth:
        fp += 1
    elif not call and truth:
        fn += 1
    else:
        tn += 1
print(f"RMSE at its own bar {BAR}: tp={tp} fp={fp} tn={tn} fn={fn}")
print(f"  precision={tp/(tp+fp) if tp+fp else 0:.4f} recall={tp/(tp+fn) if tp+fn else 0:.4f}")

print("\n" + "=" * 100)
print("B. THE 130 RMSE-FLAGGED PAIRS - HASH STATISTICS")
print("=" * 100)
_cache: dict[str, np.ndarray] = {}


def dhash(image_id: str) -> np.ndarray:
    if image_id not in _cache:
        img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
        r = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
        _cache[image_id] = (r[:, 1:] > r[:, :-1]).reshape(-1).astype(np.uint8)
    return _cache[image_id]


def phash64(image_id: str) -> int:
    img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(np.float32(small))[:8, :8]
    bits = (d > np.median(d[1:, 1:])).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


flagged = [p for p, r in row_by_pair.items()
           if r.get("normalised_rmse") is not None and r["normalised_rmse"] <= BAR]
print(f"RMSE-flagged pairs: {len(flagged)}")
d_dist, p_dist = [], []
for pair in flagged:
    a, b = pair.split("|")
    d_dist.append(int(np.count_nonzero(dhash(a) != dhash(b))))
    p_dist.append(bin(phash64(a) ^ phash64(b)).count("1"))
print(f"  dHash256 distance: min={min(d_dist)} max={max(d_dist)} median={sorted(d_dist)[len(d_dist)//2]}")
print(f"  pHash64  distance: min={min(p_dist)} max={max(p_dist)}")
print(f"  dHash256 <= 4 (production criterion): {sum(1 for d in d_dist if d <= 4)} of {len(d_dist)}")
print(f"  pHash64  <= 4 (candidate radius)    : {sum(1 for p in p_dist if p <= 4)} of {len(p_dist)}")

print("\n" + "=" * 100)
print("C. THE 1 GENUINE CROSS-SPLIT DUPLICATE")
print("=" * 100)
for pair in sorted(census_dupes):
    a, b = pair.split("|")
    row = row_by_pair[pair]
    print(f"{pair}")
    print(f"  splits          : {split_of.get(a)} / {split_of.get(b)}")
    print(f"  adjudicator ncc : {row['ncc']:.4f}")
    print(f"  dense consistency: {cen[pair]['consistency']:.4f}")
    print(f"  dense patch ncc : {cen[pair]['patch_ncc']:.4f}")
    print(f"  sift inliers    : {row['sift_inliers']} (ratio {row['sift_ratio']:.4f})")
    print(f"  normalised rmse : {row['normalised_rmse']:.4f}")
    print(f"  dHash256        : {int(np.count_nonzero(dhash(a) != dhash(b)))}")
    print(f"  pHash64         : {bin(phash64(a) ^ phash64(b)).count('1')}")

print("\n" + "=" * 100)
print("D. SIFT VERDICT vs THE CORRECTED CENSUS")
print("=" * 100)
sift_dupes = {p for p, r in row_by_pair.items() if r["sift_verdict"] == "same photograph"}
print(f"SIFT verdict confirmed {len(sift_dupes)} pairs; the census confirms {len(census_dupes)}")
print(f"  SIFT pairs the census rejects : {len(sift_dupes - census_dupes)}")
print(f"  census pairs SIFT missed        : {len(census_dupes - sift_dupes)}")

json.dump(
    {"rmse_vs_census": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
     "rmse_flagged": len(flagged),
     "dhash256_min": min(d_dist), "dhash256_max": max(d_dist),
     "dhash256_caught_by_criterion": sum(1 for d in d_dist if d <= 4),
     "phash64_min": min(p_dist), "phash64_max": max(p_dist)},
    open(output_path("_audit_rmse_vs_census.json"), "w", encoding="utf-8"), indent=2)
print("\nWROTE _audit_rmse_vs_census.json")
