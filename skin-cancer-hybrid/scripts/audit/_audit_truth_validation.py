"""Score every duplicate-detection method against the human visual ground truth.

The human labelled 79 candidate pairs by eye (DUPLICATE / DIFFERENT) after
inspecting side-by-side montages.  That is the only ground truth in this audit
that does not come from the same machinery it is meant to validate.

For every method that produced a per-pair score, this script:
  * restricts to the pairs the human actually labelled,
  * reports the confusion matrix at that method's own calibrated bar,
  * reports the single best achievable threshold (the one a real calibration
    would have to find) so a broken bar is separated from a broken method,
  * reports the AUC-style rank statistic (fraction of DUPLICATE pairs scored
    above the median DIFFERENT pair), which is threshold-free.

Then it answers the question the whole audit turns on: which methods, if any,
agree with the human eye on the cross-split leakage.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import BASE, GROUND_TRUTH, ROOT, evidence_path, output_path  # noqa: E402

gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["labels"]
sweep = json.loads(evidence_path("_audit_sweep_verdict.json").read_text(encoding="utf-8"))
adj_scores = json.loads(
    evidence_path("_audit_adjudicator_scores.json").read_text(encoding="utf-8"))["scores"]
mp_scores = json.loads(evidence_path("_audit_multipatch_scores.json").read_text(encoding="utf-8"))
lesion_scores = json.loads(evidence_path("_audit_lesion_scores.json").read_text(encoding="utf-8"))
consolidated = json.loads(evidence_path("_audit_consolidated.json").read_text(encoding="utf-8"))
sift = json.loads(evidence_path("_audit_final_leakage_verdict.json").read_text(encoding="utf-8"))

with (BASE / "master_dataset_manifest_split.csv").open(encoding="utf-8") as fh:
    manifest = list(csv.DictReader(fh))
split_of = {r["image_id"]: r["split"] for r in manifest}
label_of = {r["image_id"]: r["canonical_label"] for r in manifest}

row_by_pair = {r["pair"]: r for r in sweep["rows"]}
bar_adj = sweep["bar"]
bar_mp = consolidated["multipatch_bar"]
bar_les = json.loads(evidence_path("_audit_lesion_verdict.json").read_text(encoding="utf-8"))["bar"]

# ---- which pairs carry a human label --------------------------------------
labelled = {k: v for k, v in gt.items()}
pos_keys = {k for k, v in labelled.items() if v == "DUPLICATE"}
neg_keys = {k for k, v in labelled.items() if v == "DIFFERENT"}

print("=" * 96)
print("HUMAN GROUND TRUTH")
print("=" * 96)
print(f"labelled pairs : {len(labelled)}")
print(f"  DUPLICATE    : {len(pos_keys)}")
print(f"  DIFFERENT    : {len(neg_keys)}")
print("\nhuman DUPLICATE pairs and their splits:")
for k in sorted(pos_keys):
    a, b = k.split("|")
    print(f"  {a}({split_of.get(a)},{label_of.get(a)}) <-> {b}({split_of.get(b)},{label_of.get(b)})")

# ---- method score tables ---------------------------------------------------
METHODS = {
    "adjudicator_ncc": (lambda k: adj_scores.get(k, {}).get("best_ncc"), bar_adj),
    "multipatch_median": (lambda k: mp_scores.get(k, {}).get("median"), bar_mp),
    "lesion_score": (lambda k: lesion_scores.get(k, {}).get("score"), bar_les),
    "lesion_texture_ncc": (lambda k: lesion_scores.get(k, {}).get("texture_ncc"), None),
    "lesion_iou": (lambda k: lesion_scores.get(k, {}).get("iou"), None),
    "sweep_ncc": (lambda k: row_by_pair.get(k, {}).get("ncc"), bar_adj),
    "sift_inliers": (lambda k: row_by_pair.get(k, {}).get("sift_inliers"), 30),
    "normalised_rmse": (
        lambda k: row_by_pair.get(k, {}).get("normalised_rmse"), 0.2547),
}


def confusion(scores: dict[str, float], bar: float | None, higher_is_dup: bool = True):
    """Confusion matrix at `bar`; returns None when the bar is undefined."""
    if bar is None:
        return None
    tp = fp = tn = fn = 0
    for key, value in scores.items():
        if value is None:
            continue
        call = (value >= bar) if higher_is_dup else (value <= bar)
        truth_dup = key in pos_keys
        if call and truth_dup:
            tp += 1
        elif call and not truth_dup:
            fp += 1
        elif not call and truth_dup:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}


def best_threshold(scores: dict[str, float]):
    """Threshold that maximises balanced accuracy over all candidate cuts."""
    usable = {k: v for k, v in scores.items() if v is not None}
    if not usable:
        return None
    values = sorted(set(usable.values()))
    candidates = [v - 1e-9 for v in values] + [max(values) + 1e-9]
    best = None
    for cut in candidates:
        tp = sum(1 for k, v in usable.items() if v >= cut and k in pos_keys)
        fn = sum(1 for k, v in usable.items() if v < cut and k in pos_keys)
        fp = sum(1 for k, v in usable.items() if v >= cut and k in neg_keys)
        tn = sum(1 for k, v in usable.items() if v < cut and k in neg_keys)
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        bal = 0.5 * (tpr + tnr)
        if best is None or bal > best["balanced_accuracy"]:
            best = {"threshold": round(cut, 6), "balanced_accuracy": round(bal, 4),
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    return best


def rank_statistic(scores: dict[str, float]):
    """Threshold-free: AUC of DUPLICATE vs DIFFERENT (1.0 = perfect)."""
    usable = {k: v for k, v in scores.items() if v is not None}
    pos = [v for k, v in usable.items() if k in pos_keys]
    neg = [v for k, v in usable.items() if k in neg_keys]
    if not pos or not neg:
        return None
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return round((wins + 0.5 * ties) / (len(pos) * len(neg)), 4)


print("\n" + "=" * 96)
print("METHODS vs THE HUMAN EYE")
print("=" * 96)
results = {}
for name, (getter, bar) in METHODS.items():
    scores = {k: getter(k) for k in labelled}
    scored = {k: v for k, v in scores.items() if v is not None}
    matrix = confusion(scores, bar)
    best = best_threshold(scores)
    auc = rank_statistic(scores)
    results[name] = {"bar": bar, "n_scored": len(scored), "confusion": matrix,
                      "best": best, "auc": auc}
    print(f"\n{name}")
    print(f"  scored {len(scored)}/{len(labelled)} labelled pairs")
    if matrix:
        print(f"  at its own bar {bar}: tp={matrix['tp']} fp={matrix['fp']} "
              f"tn={matrix['tn']} fn={matrix['fn']} "
              f"prec={matrix['precision']} rec={matrix['recall']}")
    if best:
        print(f"  best achievable threshold {best['threshold']}: "
              f"balanced_acc={best['balanced_accuracy']} "
              f"tp={best['tp']} fp={best['fp']} tn={best['tn']} fn={best['fn']}")
    print(f"  AUC (threshold-free) = {auc}")

# ---- the verdict methods, scored on the human set -------------------------
print("\n" + "=" * 96)
print("VERDICT METHODS vs THE HUMAN EYE")
print("=" * 96)


def score_verdict(name: str, duplicates: set[str], source: str):
    tp = len(duplicates & pos_keys)
    fp = len(duplicates & neg_keys)
    fn = len(pos_keys - duplicates)
    tn = len(neg_keys - duplicates)
    print(f"\n{name}  [{source}]")
    print(f"  calls {len(duplicates)} pairs duplicates")
    print(f"  tp={tp} fp={fp} tn={tn} fn={fn}")
    print(f"  precision={tp / (tp + fp):.4f} recall={tp / (tp + fn):.4f}" if tp + fp and tp + fn else "")
    if fp:
        print(f"  FALSE POSITIVES ({fp}):")
        for k in sorted(duplicates & neg_keys):
            print(f"    {k}")
    if fn:
        print(f"  MISSED ({fn}):")
        for k in sorted(pos_keys - duplicates):
            print(f"    {k}")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


verdicts = {
    "SIFT (the report's original claim)": set(sift["confirmed_pairs"]),
    "adjudicator over all 379": set(sweep["confirmed_pairs"]),
    "adjudicator transitivity clusters": set(consolidated["final_pairs"]),
    "lesion metric": set(json.loads(
        evidence_path("_audit_lesion_verdict.json").read_text(encoding="utf-8"))["confirmed_pairs"]),
}
verdict_results = {}
for name, dupes in verdicts.items():
    verdict_results[name] = score_verdict(name, dupes, "scored against the human eye")

# ---- where the human eye and each method disagree --------------------------
print("\n" + "=" * 96)
print("HUMAN DUPLICATE PAIRS - WHAT EACH SCORE LOOKS LIKE")
print("=" * 96)
header = f"{'pair':<32}" + "".join(f"{n[:13]:>14}" for n in METHODS)
print(header)
for k in sorted(pos_keys):
    line = f"{k:<32}"
    for name, (getter, _bar) in METHODS.items():
        value = getter(k)
        line += f"{('-' if value is None else f'{value:.4f}'):>14}"
    print(line)

print("\n" + "=" * 96)
print("SPLIT EXPOSURE UNDER THE HUMAN VERDICT")
print("=" * 96)
confirmed_by_eye = set(pos_keys)
images = set()
for k in confirmed_by_eye:
    images.update(k.split("|"))
print(f"images involved: {len(images)}")
print(f"by split: ", end="")
from collections import Counter
# sorted so the report is byte-identical across runs (set iteration order varies)
print(dict(sorted(Counter(split_of[i] for i in images).items())))
test_images = sorted(i for i in images if split_of.get(i) == "test")
print(f"test images involved: {len(test_images)} -> {test_images}")
train_dup = sorted(
    i for i in test_images
    if any(tuple(sorted((i, j.split('|')[0]))) in confirmed_by_eye
           for j in images if split_of.get(j.split('|')[0]) == "train"))
print(f"test images with a train duplicate: {len(train_dup)} -> {train_dup}")
conflicting = [k for k in sorted(confirmed_by_eye)
               if label_of[k.split('|')[0]] != label_of[k.split('|')[1]]]
print(f"pairs with conflicting labels: {len(conflicting)} -> {conflicting}")

json.dump(
    {
        "human_labels": {"labelled": len(labelled), "duplicate": len(pos_keys),
                         "different": len(neg_keys)},
        "methods": results,
        "verdicts": verdict_results,
        "human_duplicate_pairs": sorted(pos_keys),
        "human_confirmed_images": sorted(images),
        "human_test_images_with_train_duplicate": train_dup,
        "human_conflicting_label_pairs": conflicting,
    },
    open(output_path("_audit_truth_validation.json"), "w", encoding="utf-8"), indent=2)
print("\nWROTE _audit_truth_validation.json")
