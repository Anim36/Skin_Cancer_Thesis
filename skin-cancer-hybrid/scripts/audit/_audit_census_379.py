"""Complete the cross-split duplicate census over ALL 379 candidates.

The human labelling pass covered 79 of the 379 cross-split candidates.  The
remaining 300 were never examined by eye, so a corrected verdict that quotes
only the human-labelled subset is still incomplete.

The dense-match location-consistency signal separates the human's two classes
with no overlap (DUPLICATE 0.8760 .. 1.0000, DIFFERENT 0.0083 .. 0.7273), so
it is used here to classify all 379 candidates, and the human labels are used
as a held-out check on the subset that has them.

Writes one line per pair as it goes, so progress survives an interruption.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import BASE, GROUND_TRUTH, ROOT, evidence_path, output_path  # noqa: E402

cv2.setNumThreads(1)

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
path_of = {r["image_id"]: r["image_path"] for r in manifest}
split_of = {r["image_id"]: r["split"] for r in manifest}
label_of = {r["image_id"]: r["canonical_label"] for r in manifest}
lesion_of = {r["image_id"]: r["lesion_id"] for r in manifest}

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
sweep = json.loads(evidence_path("_audit_sweep_verdict.json").read_text(encoding="utf-8"))
sift = json.loads(evidence_path("_audit_final_leakage_verdict.json").read_text(encoding="utf-8"))

SIZE, PATCH, STRIDE = 192, 32, 16
_cache: dict[str, np.ndarray] = {}


def load_flat(image_id: str) -> np.ndarray:
    if image_id in _cache:
        return _cache[image_id]
    img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"unreadable {image_id}")
    h, w = img.shape
    side = min(h, w)
    cropped = img[(h - side) // 2 : (h - side) // 2 + side,
                  (w - side) // 2 : (w - side) // 2 + side]
    small = cv2.resize(cropped, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred = cv2.GaussianBlur(small, (0, 0), 15.0)
    corrected = small / np.maximum(blurred, 1.0)
    out = (corrected - corrected.mean()) / max(corrected.std(), 1e-6)
    _cache[image_id] = out
    return out


def dense(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    nccs, dxs, dys = [], [], []
    for y in range(0, SIZE - PATCH + 1, STRIDE):
        for x in range(0, SIZE - PATCH + 1, STRIDE):
            tpl = a[y : y + PATCH, x : x + PATCH]
            tpl = tpl - tpl.mean()
            if tpl.std() < 1e-6:
                continue
            resp = cv2.matchTemplate(b, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(resp)
            nccs.append(float(best))
            dxs.append(float(loc[0] - x))
            dys.append(float(loc[1] - y))
    ncc = np.array(nccs)
    dx, dy = np.array(dxs), np.array(dys)
    cx, cy = float(np.median(dx)), float(np.median(dy))
    dist = np.sqrt((dx - cx) ** 2 + (dy - cy) ** 2)
    return float(np.median(ncc)), float((dist <= 4).mean())


BAR = 0.80
rows = sweep["rows"]
out_path = output_path("_audit_census_379.json")
partial_path = output_path("_audit_census_379_partial.json")

results: list[dict] = []
if partial_path.is_file():
    results = json.loads(partial_path.read_text(encoding="utf-8"))
    print(f"resuming with {len(results)} pairs already done", flush=True)

done = {r["pair"] for r in results}
started = time.time()
for index, row in enumerate(rows, start=1):
    key = row["pair"]
    if key in done:
        continue
    a, b = row["a"], row["b"]
    ncc, cons = dense(load_flat(a), load_flat(b))
    results.append({
        "pair": key, "a": a, "b": b,
        "a_split": row["a_split"], "b_split": row["b_split"],
        "a_label": row["a_label"], "b_label": row["b_label"],
        "patch_ncc": round(ncc, 4), "consistency": round(cons, 4),
        "verdict": "same photograph" if cons >= BAR else "different images",
        "human": gt.get(key),
    })
    if index % 20 == 0:
        partial_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        elapsed = time.time() - started
        print(f"{index}/{len(rows)}  {elapsed:.0f}s  "
              f"{(len(rows)-index) * elapsed / max(index,1):.0f}s left", flush=True)

partial_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
out_path.write_text(json.dumps({"bar": BAR, "rows": results}, indent=2), encoding="utf-8")

print("\n" + "=" * 104)
print(f"DENSE-MATCH CENSUS OVER ALL {len(results)} CROSS-SPLIT CANDIDATES (bar {BAR})")
print("=" * 104)
dupes = [r for r in results if r["verdict"] == "same photograph"]
print(f"candidates classified 'same photograph': {len(dupes)} of {len(results)}")
print(f"\n{'pair':<32}{'ncc':>9}{'consist':>9}  {'splits':<24}{'labels':<12}{'human'}")
for r in sorted(dupes, key=lambda r: -r["consistency"]):
    print(f"{r['pair']:<32}{r['patch_ncc']:>9.4f}{r['consistency']:>9.4f}  "
          f"{r['a_split']+'/'+r['b_split']:<24}"
          f"{r['a_label']+'/'+r['b_label']:<12}{r['human'] or '-'}")

print("\n" + "=" * 104)
print("HELD-OUT CHECK ON THE 79 HUMAN-LABELLED PAIRS")
print("=" * 104)
lab = [r for r in results if r["human"]]
tp = sum(1 for r in lab if r["verdict"] == "same photograph" and r["human"] == "DUPLICATE")
fp = sum(1 for r in lab if r["verdict"] == "same photograph" and r["human"] == "DIFFERENT")
fn = sum(1 for r in lab if r["verdict"] == "different images" and r["human"] == "DUPLICATE")
tn = len(lab) - tp - fp - fn
print(f"tp={tp} fp={fp} tn={tn} fn={fn}  "
      f"precision={tp/(tp+fp) if tp+fp else 0:.4f} recall={tp/(tp+fn) if tp+fn else 0:.4f}")
for r in lab:
    if (r["verdict"] == "same photograph") != (r["human"] == "DUPLICATE"):
        print(f"  DISAGREEMENT: {r['pair']} human={r['human']} "
              f"ncc={r['patch_ncc']} consistency={r['consistency']}")

print("\n" + "=" * 104)
print("EXPOSURE UNDER THE CENSUS")
print("=" * 104)
images = set()
for r in dupes:
    images.update((r["a"], r["b"]))
print(f"images involved: {len(images)}  by split: "
      f"{ {s: sum(1 for i in images if split_of.get(i) == s) for s in ('train','validation','test')} }")
test_imgs = sorted(i for i in images if split_of.get(i) == "test")
train_dup = sorted(r["a"] if r["b_split"] == "train" else r["b"]
                   for r in dupes if "test" in (r["a_split"], r["b_split"])
                   and "train" in (r["a_split"], r["b_split"]))
print(f"test images involved: {len(test_imgs)} -> {test_imgs}")
print(f"test images with a train duplicate: {len(train_dup)} -> {train_dup}")
print(f"pairs with conflicting labels: "
      f"{sum(1 for r in dupes if r['a_label'] != r['b_label'])}")
print(f"pairs sharing a lesion_id: "
      f"{sum(1 for r in dupes if lesion_of.get(r['a']) == lesion_of.get(r['b']))}")

sift_keys = {"|".join(sorted(p.split("|"))) for p in sift["confirmed_pairs"]}
census_keys = {r["pair"] for r in dupes}
print(f"\nthe report's 9 SIFT pairs: {len(sift_keys & census_keys)} of 9 are in the census")
print(f"census pairs NOT in the report's 9: {sorted(census_keys - sift_keys)}")

print("\nWROTE _audit_census_379.json")
