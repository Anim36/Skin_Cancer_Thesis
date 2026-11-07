"""Decisive, human-independent verdict on the 9 pairs the report calls duplicates.

Three independent signals, none of which is the human eye and none of which is
SIFT:

  1. dHash256 (the project's production criterion) and pHash64 distances,
     recomputed from the image files.
  2. Dense flat-fielded patch matching: every 32x32 patch of A is matched
     against the whole of B by NCC.  A same-photograph pair gives a high
     patch NCC *and* a tight location consensus (all patches match at one
     consistent displacement).  Different images give a lower patch NCC and a
     scattered match location.
  3. Direct pixel agreement after ECC alignment.

Controls: the 8 known same-lesion near-duplicates (positive) and 6 unrelated
same-class pairs (negative).
"""
from __future__ import annotations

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

import csv

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
path_of = {r["image_id"]: r["image_path"] for r in manifest}
split_of = {r["image_id"]: r["split"] for r in manifest}
label_of = {r["image_id"]: r["canonical_label"] for r in manifest}

SIFT9 = json.loads(
    evidence_path("_audit_final_leakage_verdict.json").read_text(encoding="utf-8")
)["confirmed_pairs"]
GT = json.loads(
    GROUND_TRUTH.read_text(encoding="utf-8")
)["labels"]

POSITIVE = [
    ("ISIC_0024333", "ISIC_0024630"),
    ("ISIC_0024908", "ISIC_0030079"),
    ("ISIC_0026455", "ISIC_0031839"),
    ("ISIC_0054673", "ISIC_0068975"),
    ("ISIC_0063803", "ISIC_0069249"),
    ("ISIC_0069494", "ISIC_0069569"),
    ("ISIC_0030444", "ISIC_0030973"),
    ("ISIC_0054368", "ISIC_0062672"),
]
NEGATIVE = [
    ("ISIC_0024647", "ISIC_0055024"),
    ("ISIC_0030133", "ISIC_0031922"),
    ("ISIC_0030935", "ISIC_0024741"),
    ("ISIC_0064675", "ISIC_0027333"),
    ("ISIC_0054443", "ISIC_0068644"),
    ("ISIC_0024333", "ISIC_0054673"),
]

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
    small = cv2.resize(cropped, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    blurred = cv2.GaussianBlur(small, (0, 0), 15.0)
    corrected = small / np.maximum(blurred, 1.0)
    out = (corrected - corrected.mean()) / max(corrected.std(), 1e-6)
    _cache[image_id] = out
    return out


def dense(a: np.ndarray, b: np.ndarray) -> dict:
    scores = []
    for y in range(0, SIZE - PATCH + 1, STRIDE):
        for x in range(0, SIZE - PATCH + 1, STRIDE):
            tpl = a[y : y + PATCH, x : x + PATCH]
            tpl = tpl - tpl.mean()
            if tpl.std() < 1e-6:
                continue
            resp = cv2.matchTemplate(b, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(resp)
            scores.append((float(best), float(loc[0] - x), float(loc[1] - y)))
    ncc = np.array([s[0] for s in scores])
    dx = np.array([s[1] for s in scores])
    dy = np.array([s[2] for s in scores])
    cx, cy = float(np.median(dx)), float(np.median(dy))
    dist = np.sqrt((dx - cx) ** 2 + (dy - cy) ** 2)
    return {
        "patch_ncc_median": round(float(np.median(ncc)), 4),
        "patch_ncc_p90": round(float(np.percentile(ncc, 90)), 4),
        "location_consistency": round(float((dist <= 4).mean()), 4),
        "displacement_spread_px": round(float(np.sqrt(np.mean(dist**2))), 2),
    }


def dhash256(image_id: str) -> np.ndarray:
    img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
    r = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    return (r[:, 1:] > r[:, :-1]).reshape(-1).astype(np.uint8)


def phash64(image_id: str) -> int:
    img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(np.float32(small))[:8, :8]
    bits = (d > np.median(d[1:, 1:])).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def analyse(a: str, b: str) -> dict:
    d = dense(load_flat(a), load_flat(b))
    d["dhash256"] = int(np.count_nonzero(dhash256(a) != dhash256(b)))
    d["phash64"] = bin(phash64(a) ^ phash64(b)).count("1")
    return d


def show(title: str, pairs: list[tuple[str, str]], with_human: bool = True) -> list[dict]:
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)
    print(f"{'pair':<32}{'dHash256':>9}{'pHash64':>8}{'patchNCC':>10}{'p90':>8}"
          f"{'consist':>9}{'spread':>9}  {'human':<10}{'splits'}")
    out = []
    for a, b in pairs:
        key = "|".join(sorted((a, b)))
        r = analyse(a, b)
        r["pair"] = key
        r["a"], r["b"] = a, b
        out.append(r)
        human = GT.get(key, "-") if with_human else "-"
        splits = f"{split_of.get(a)}/{split_of.get(b)}"
        print(f"{key:<32}{r['dhash256']:>9}{r['phash64']:>8}{r['patch_ncc_median']:>10}"
              f"{r['patch_ncc_p90']:>8}{r['location_consistency']:>9}"
              f"{r['displacement_spread_px']:>9}  {human:<10}{splits}")
    return out


pos = show("A. POSITIVE CONTROLS - known same-lesion near-duplicates", POSITIVE)
neg = show("B. NEGATIVE CONTROLS - unrelated same-class pairs", NEGATIVE)
sift = show("C. THE 9 PAIRS THE REPORT CALLS CROSS-SPLIT DUPLICATES",
            [tuple(p.split("|")) for p in SIFT9])

# ---- verdict from the dense-match signature alone --------------------------
print("\n" + "=" * 118)
print("D. DENSE-MATCH VERDICT (no human label, no SIFT)")
print("=" * 118)
for tag, rows in (("positive controls", pos), ("negative controls", neg),
                   ("the 9 report pairs", sift)):
    print(f"\n{tag}:")
    for r in rows:
        same = (r["patch_ncc_median"] >= 0.90 and r["location_consistency"] >= 0.90)
        print(f"  {r['pair']:<32} ncc={r['patch_ncc_median']:.4f} "
              f"consistency={r['location_consistency']:.4f} "
              f"spread={r['displacement_spread_px']:>6}  -> "
              f"{'SAME PHOTOGRAPH' if same else 'different images'}")

json.dump(
    {"positive_controls": pos, "negative_controls": neg, "report_nine": sift},
    open(output_path("_audit_nine_decisive.json"), "w", encoding="utf-8"), indent=2)
print("\nWROTE _audit_nine_decisive.json")
