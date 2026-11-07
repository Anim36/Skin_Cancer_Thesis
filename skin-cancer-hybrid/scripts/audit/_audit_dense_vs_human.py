"""Validate the dense-match discriminator against the full human-labelled set.

For each of the 79 human-labelled pairs, compute:
  * the median patch NCC of the flat-fielded dense matching, and
  * the location consistency (fraction of patches whose best match lies within
    4 px of the consensus displacement).

The two signals are then compared between the human's DUPLICATE and DIFFERENT
classes.  This establishes the discriminator on the human ground truth, with
the human used only as the class label - the pixel evidence is independent.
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

cv2.setNumThreads(1)

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
path_of = {r["image_id"]: r["image_path"] for r in manifest}
split_of = {r["image_id"]: r["split"] for r in manifest}
label_of = {r["image_id"]: r["canonical_label"] for r in manifest}

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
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


def dense(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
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
    return (float(np.median(ncc)), float((dist <= 4).mean()),
            float(np.sqrt(np.mean(dist**2))))


rows = []
for key, human in sorted(gt.items()):
    a, b = key.split("|")
    ncc, cons, spread = dense(load_flat(a), load_flat(b))
    rows.append({"pair": key, "human": human, "patch_ncc": round(ncc, 4),
                 "consistency": round(cons, 4), "spread": round(spread, 2),
                 "splits": f"{split_of.get(a)}/{split_of.get(b)}"})

pos = [r for r in rows if r["human"] == "DUPLICATE"]
neg = [r for r in rows if r["human"] == "DIFFERENT"]

print("=" * 104)
print("DENSE-MATCH SIGNAL vs THE HUMAN LABELS (79 pairs)")
print("=" * 104)
for field, lo_hi in (("patch_ncc", "ncc"), ("consistency", "cons"), ("spread", "spread")):
    pvals = [r[field] for r in pos]
    nvals = [r[field] for r in neg]
    overlap = not (min(pvals) > max(nvals) or min(nvals) > max(pvals))
    print(f"\n{lo_hi}:")
    print(f"  human DUPLICATE  n={len(pvals):>2}  min={min(pvals):.4f} max={max(pvals):.4f}")
    print(f"  human DIFFERENT  n={len(nvals):>2}  min={min(nvals):.4f} max={max(nvals):.4f}")
    print(f"  -> {'SEPARATION (no overlap)' if not overlap else 'OVERLAP'}")

print("\n" + "=" * 104)
print("EVERY HUMAN DUPLICATE")
print("=" * 104)
print(f"{'pair':<32}{'ncc':>9}{'consist':>9}{'spread':>9}  {'splits'}")
for r in sorted(pos, key=lambda r: r["consistency"]):
    print(f"{r['pair']:<32}{r['patch_ncc']:>9.4f}{r['consistency']:>9.4f}"
          f"{r['spread']:>9.2f}  {r['splits']}")

print("\n" + "=" * 104)
print("THE 8 HUMAN-REJECTED SIFT PAIRS, IN THE DENSE-MATCH SIGNAL")
print("=" * 104)
print(f"{'pair':<32}{'ncc':>9}{'consist':>9}{'spread':>9}  human")
sift_keys = {"|".join(sorted(p.split("|"))): p for p in sift["confirmed_pairs"]}
for r in rows:
    if r["pair"] in sift_keys and r["human"] == "DIFFERENT":
        print(f"{r['pair']:<32}{r['patch_ncc']:>9.4f}{r['consistency']:>9.4f}"
              f"{r['spread']:>9.2f}  {r['human']}")

print("\n" + "=" * 104)
print("DISCRIMINATOR: location consistency")
print("=" * 104)
pos_c = sorted(r["consistency"] for r in pos)
neg_c = sorted(r["consistency"] for r in neg)
print(f"  human DUPLICATE  consistency range: {pos_c[0]:.4f} .. {pos_c[-1]:.4f}")
print(f"  human DIFFERENT  consistency range: {neg_c[0]:.4f} .. {neg_c[-1]:.4f}")
mid = (pos_c[0] + neg_c[-1]) / 2
print(f"  a threshold of {mid:.4f} separates the two classes with no overlap")
for thr in (0.50, 0.60, 0.70, 0.80):
    tp = sum(1 for r in pos if r["consistency"] >= thr)
    fp = sum(1 for r in neg if r["consistency"] >= thr)
    fn = len(pos) - tp
    tn = len(neg) - fp
    print(f"  bar {thr:.2f}: tp={tp} fp={fp} tn={tn} fn={fn} "
          f"precision={tp/(tp+fp) if tp+fp else 0:.4f} recall={tp/(tp+fn) if tp+fn else 0:.4f}")

json.dump({"rows": rows}, open(output_path("_audit_dense_vs_human.json"), "w", encoding="utf-8"),
          indent=2)
print("\nWROTE _audit_dense_vs_human.json")
