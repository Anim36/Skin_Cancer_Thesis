"""Where did the report's 'catches 7 of the 9' figure come from?

The report (§2.4) says the shipped criterion - a 256-bit dHash at Hamming
distance <= 4 - catches 7 of the 9 confirmed duplicates.  The code that
produced that number (_audit_final_verdict.py) did NOT recompute hashes from
disk: it read the `phash` column of `image_phash_inventory.csv`.  This script
compares the inventory's hash against the production implementation's hash and
recomputes the coverage both ways.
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

with (BASE / "image_phash_inventory.csv").open(encoding="utf-8") as fh:
    inventory = list(csv.DictReader(fh))
print("inventory columns:", list(inventory[0].keys()))
sample = inventory[0]
print("inventory phash sample:", sample.get("phash"),
      "length:", len(sample.get("phash", "")))
print("inventory rows:", len(inventory))

inv_phash = {r["image_name"]: r["phash"] for r in inventory}

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
sift = json.loads(evidence_path("_audit_final_leakage_verdict.json").read_text(encoding="utf-8"))
pos = {k for k, v in gt.items() if v == "DUPLICATE"}


def production_dhash(image_id: str) -> np.ndarray:
    """Exactly data/deduplication.py:compute_perceptual_hash(path, hash_size=16)."""
    img = cv2.imread(str(ROOT / path_of[image_id]), cv2.IMREAD_GRAYSCALE)
    resized = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).reshape(-1).astype(np.uint8)


def inv_distance(a: str, b: str) -> int | None:
    ka, kb = inv_phash.get(f"{a}.jpg"), inv_phash.get(f"{b}.jpg")
    if not ka or not kb or len(ka) != len(kb):
        return None
    return sum(1 for x, y in zip(ka, kb) if x != y)


print("\n" + "=" * 104)
print("A. THE REPORT'S 9 CLAIMED PAIRS - BOTH HASHES")
print("=" * 104)
print(f"{'pair':<32}{'inv_phash':>10}{'prod_dHash256':>14}   human")
inv_caught = prod_caught = 0
for pair in sift["confirmed_pairs"]:
    a, b = pair.split("|")
    key = "|".join(sorted((a, b)))
    di = inv_distance(a, b)
    dp = int(np.count_nonzero(production_dhash(a) != production_dhash(b)))
    inv_caught += di is not None and di <= 4
    prod_caught += dp <= 4
    print(f"{key:<32}{str(di):>10}{dp:>14}   {gt.get(key, 'not labelled')}")
print(f"\ninventory-hash criterion (<=4) catches : {inv_caught} of 9")
print(f"production dHash256 criterion (<=4) catches: {prod_caught} of 9")

print("\n" + "=" * 104)
print("B. THE 9 HUMAN-CONFIRMED DUPLICATES - BOTH HASHES")
print("=" * 104)
print(f"{'pair':<32}{'inv_phash':>10}{'prod_dHash256':>14}")
inv_caught2 = prod_caught2 = 0
for key in sorted(pos):
    a, b = key.split("|")
    di = inv_distance(a, b)
    dp = int(np.count_nonzero(production_dhash(a) != production_dhash(b)))
    inv_caught2 += di is not None and di <= 4
    prod_caught2 += dp <= 4
    print(f"{key:<32}{str(di):>10}{dp:>14}")
print(f"\ninventory-hash criterion (<=4) catches : {inv_caught2} of 9")
print(f"production dHash256 criterion (<=4) catches: {prod_caught2} of 9")

print("\n" + "=" * 104)
print("C. WHAT THE INVENTORY HASH ACTUALLY IS")
print("=" * 104)
lengths = {len(r["phash"]) for r in inventory if r.get("phash")}
print(f"distinct inventory hash lengths: {sorted(lengths)}")
print("a 256-bit dHash would be 256 chars; a 64-bit pHash is 16 hex chars")

json.dump(
    {
        "report_nine": {
            "inventory_hash_catches": inv_caught,
            "production_dhash256_catches": prod_caught,
        },
        "human_nine": {
            "inventory_hash_catches": inv_caught2,
            "production_dhash256_catches": prod_caught2,
        },
        "inventory_hash_lengths": sorted(lengths),
    },
    open(output_path("_audit_hash_source.json"), "w", encoding="utf-8"), indent=2)
print("\nWROTE _audit_hash_source.json")
