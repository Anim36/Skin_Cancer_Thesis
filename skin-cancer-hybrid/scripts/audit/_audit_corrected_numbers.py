"""Recompute every number the report states, under the human ground truth.

The report (13:30) predates the human ground truth (14:21).  This script
recomputes the report's own quantities from the corrected verdict so the
rewritten report quotes measured numbers, not carried-over ones.

Corrected verdict:
  * the 9 "confirmed cross-split duplicates" are, per the human eye and per an
    independent dense-match test, 1 genuine duplicate + 8 different images;
  * the adjudicator NCC metric separates the human's classes perfectly
    (AUC 1.0) but its calibrated bar (0.6265) was set on a calibration
    population that does not resemble the candidate population;
  * the correct bar is the human boundary, ~0.90.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import BASE, GROUND_TRUTH, ROOT, evidence_path, output_path  # noqa: E402

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
split_of = {r["image_id"]: r["split"] for r in manifest}
label_of = {r["image_id"]: r["canonical_label"] for r in manifest}

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
sweep = json.loads(evidence_path("_audit_sweep_verdict.json").read_text(encoding="utf-8"))
adj = json.loads(evidence_path("_audit_adjudicator_scores.json").read_text(encoding="utf-8"))["scores"]
sift = json.loads(evidence_path("_audit_final_leakage_verdict.json").read_text(encoding="utf-8"))
consolidated = json.loads(evidence_path("_audit_consolidated.json").read_text(encoding="utf-8"))

pos = {k for k, v in gt.items() if v == "DUPLICATE"}
neg = {k for k, v in gt.items() if v == "DIFFERENT"}
row_by_pair = {r["pair"]: r for r in sweep["rows"]}


def cross(key: str) -> bool:
    a, b = key.split("|")
    return split_of.get(a) != split_of.get(b)


print("=" * 100)
print("1. MANIFEST")
print("=" * 100)
print(f"rows: {len(manifest)}")
print("by split:", dict(Counter(r["split"] for r in manifest)))
print("by dataset:", dict(Counter(r["dataset"] for r in manifest)))
print(f"phash_group is per-image constant: "
      f"{all(r['phash_group'] == 'IMAGE:' + r['image_id'] for r in manifest)}")
print(f"patient_id populated rows: {sum(1 for r in manifest if r['patient_id'].strip())}")
print(f"sha256 duplicate image_ids: "
      f"{len(manifest) - len({r['sha256'] for r in manifest})}")

print("\n" + "=" * 100)
print("2. THE 9 PAIRS THE REPORT CALLS CROSS-SPLIT DUPLICATES - CORRECTED")
print("=" * 100)
print(f"{'pair':<32}{'human':<11}{'adj_ncc':>9}{'sift_inl':>10}{'dHash256':>9}"
      f"{'splits':<24}{'labels':<12}")
genuine, rejected = [], []
for pair in sift["confirmed_pairs"]:
    a, b = pair.split("|")
    key = "|".join(sorted((a, b)))
    row = row_by_pair.get(key, {})
    human = gt.get(key, "not labelled")
    dh = ""
    print(f"{key:<32}{human:<11}{row.get('ncc', float('nan')):>9.4f}"
          f"{row.get('sift_inliers', '-'):>10}{dh:>9}"
          f"{split_of.get(a)+'/'+split_of.get(b):<24}"
          f"{label_of.get(a)+'/'+label_of.get(b):<12}")
    (genuine if human == "DUPLICATE" else rejected).append(key)

print(f"\ngenuine duplicates : {len(genuine)} -> {genuine}")
print(f"rejected as different images: {len(rejected)}")
for k in rejected:
    print(f"  {k:<32} adj_ncc={row_by_pair[k]['ncc']:.4f} "
          f"sift_inliers={row_by_pair[k]['sift_inliers']}")

print("\n" + "=" * 100)
print("3. EXPOSURE UNDER THE CORRECTED VERDICT")
print("=" * 100)
cross_dups = sorted(k for k in pos if cross(k))
print(f"human-confirmed cross-split duplicate pairs: {len(cross_dups)}")
for k in cross_dups:
    a, b = k.split("|")
    print(f"  {k}  splits {split_of.get(a)}/{split_of.get(b)} "
          f"labels {label_of.get(a)}/{label_of.get(b)}")
images = set()
for k in cross_dups:
    images.update(k.split("|"))
print(f"\nimages involved: {len(images)}  by split: {dict(Counter(split_of[i] for i in images))}")
test_imgs = sorted(i for i in images if split_of.get(i) == "test")
print(f"test images involved: {len(test_imgs)} -> {test_imgs}")
train_dup = sorted(i for i in test_imgs
                   if any(sorted((i, k.split('|')[0])) == tuple(sorted(k.split('|')))
                          for k in cross_dups
                          for k in [k] if split_of.get(k.split('|')[0]) == "train"))
print(f"test images with a train duplicate: {len(train_dup)} -> {train_dup}")
conflicting = [k for k in cross_dups if label_of[k.split('|')[0]] != label_of[k.split('|')[1]]]
print(f"cross-split pairs with conflicting labels: {len(conflicting)} -> {conflicting}")

print("\n" + "=" * 100)
print("4. WHERE THE ADJUDICATOR BAR SHOULD SIT")
print("=" * 100)
labelled_cross = [k for k in gt if cross(k)]
dups = sorted((adj[k]["best_ncc"], k) for k in labelled_cross
               if k in pos and k in adj and adj[k]["best_ncc"] is not None)
diffs = sorted((adj[k]["best_ncc"], k) for k in labelled_cross
                if k in neg and k in adj and adj[k]["best_ncc"] is not None)
print(f"lowest human-DUPLICATE cross-split adj_ncc : {dups[0][0]:.4f}  ({dups[0][1]})")
print(f"highest human-DIFFERENT cross-split adj_ncc: {diffs[-1][0]:.4f}  ({diffs[-1][1]})")
print(f"separation margin: {dups[0][0] - diffs[-1][0]:.4f}")

for bar in (0.6265, 0.70, 0.80, 0.8771, 0.90, 0.9015, 0.95):
    hits = [k for k, v in row_by_pair.items()
            if v["ncc"] >= bar and k in gt]
    fp = [k for k in hits if k in neg]
    tp = [k for k in hits if k in pos]
    print(f"  bar {bar:.4f}: {len(hits):>3} of 379 candidates survive; "
          f"among the {len(gt)} human-labelled: tp={len(tp)} fp={len(fp)}")

print("\n" + "=" * 100)
print("5. CANDIDATES AT THE CORRECTED BAR")
print("=" * 100)
for bar in (0.90, 0.9015):
    survivors = sorted(p for p, v in row_by_pair.items() if v["ncc"] >= bar)
    print(f"\nbar {bar}: {len(survivors)} candidate(s) survive out of 379")
    for p in survivors:
        a, b = p.split("|")
        print(f"  {p}  splits {split_of.get(a)}/{split_of.get(b)} "
              f"labels {label_of.get(a)}/{label_of.get(b)} "
              f"human={gt.get(p, 'NOT LABELLED')}")

print("\n" + "=" * 100)
print("6. SAME-SPLIT HUMAN DUPLICATES - a grouping problem, not leakage")
print("=" * 100)
same = sorted(k for k in pos if not cross(k))
for k in same:
    a, b = k.split("|")
    print(f"  {k}  split {split_of.get(a)}/{split_of.get(b)} "
          f"labels {label_of.get(a)}/{label_of.get(b)}")
same_images = set()
for k in same:
    same_images.update(k.split("|"))
print(f"images involved: {len(same_images)}")

print("\n" + "=" * 100)
print("7. PRODUCTION CRITERION COVERAGE ON THE CORRECTED SET")
print("=" * 100)
print(f"the production criterion is a 256-bit dHash at Hamming distance <= 4")
print(f"({sum(1 for r in manifest if r['sha256'])} images hashed; see §2.4 of the report)")
print(f"the human-confirmed duplicate set is {len(pos)} pairs, of which "
      f"{len(cross_dups)} cross-split")

json.dump(
    {
        "manifest_rows": len(manifest),
        "report_nine_verdict": {
            "genuine": genuine,
            "rejected": rejected,
        },
        "cross_split_duplicates": cross_dups,
        "same_split_duplicates": same,
        "images_involved_cross_split": sorted(images),
        "test_images_with_train_duplicate": train_dup,
        "conflicting_label_cross_split_pairs": conflicting,
        "adjudicator_bar_corrected": {
            "lowest_human_duplicate_cross_split": dups[0][0],
            "highest_human_different_cross_split": diffs[-1][0],
            "margin": round(dups[0][0] - diffs[-1][0], 4),
        },
    },
    open(output_path("_audit_corrected_numbers.json"), "w", encoding="utf-8"), indent=2)
print("\nWROTE _audit_corrected_numbers.json")
