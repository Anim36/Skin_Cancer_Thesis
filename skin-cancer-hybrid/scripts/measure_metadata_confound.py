"""Measure the clinical-metadata coverage and the metadata/label confound.

Every figure the final evaluation report quotes about metadata coverage and
about the non-causal association between metadata and the class label is
recomputed here, using the project's **own** metadata join
(:mod:`data.metadata_join`) against the audited manifest, so the numbers come
from the same code path that produced the training run.

Inputs (read-only)
------------------
``reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv``
    The audited manifest.
``data/raw/ham10000/HAM10000_images/HAM10000_metadata`` and
``data/raw/isic2019/ISIC_2019_Training_Metadata.csv``
    The raw clinical annotations.  Present only when the datasets have been
    downloaded; the coverage section degrades gracefully without them.

Outputs
-------
A report to stdout, and a machine-readable summary to
``reports/final_evaluation/hybrid_20261114-103420/metadata_confound.json``.

Usage
-----
``python scripts/measure_metadata_confound.py``
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from data.location import MISSING_TOKEN
from data.metadata_join import join_metadata

MANIFEST = ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
OUT = (
    ROOT
    / "reports"
    / "final_evaluation"
    / "hybrid_20261114-103420"
    / "metadata_confound.json"
)
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
UNUSABLE_SITE = {"<UNMAPPED>", MISSING_TOKEN}


def main() -> int:
    manifest = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    joined = join_metadata(manifest, ROOT)
    frame = joined.frame
    total = len(frame)

    summary: dict[str, object] = {}

    # -- 1. coverage ------------------------------------------------------
    age = int((frame["age"] != MISSING_TOKEN).sum())
    sex = int((frame["sex"] != MISSING_TOKEN).sum())
    raw_site = int(
        ((frame["location_ham"] != MISSING_TOKEN) | (frame["location_isic"] != MISSING_TOKEN)).sum()
    )
    usable_site = int((~frame["location_normalized"].isin(UNUSABLE_SITE)).sum())

    print("=" * 78)
    print("1. METADATA COVERAGE OVER THE WHOLE MANIFEST")
    print("=" * 78)
    print(f"  manifest rows                 : {total}")
    print(f"  rows carrying an age          : {age} / {total} "
          f"({100.0 * age / total:.2f} %)")
    print(f"  rows carrying a sex           : {sex} / {total} "
          f"({100.0 * sex / total:.2f} %)")
    print(f"  rows carrying a raw site      : {raw_site} / {total} "
          f"({100.0 * raw_site / total:.2f} %)")
    print(f"  rows carrying a usable site   : {usable_site} / {total} "
          f"({100.0 * usable_site / total:.2f} %)")
    print(f"  rows with an unusable site    : {total - usable_site} / {total} "
          f"({100.0 * (total - usable_site) / total:.2f} %)")
    print()

    print("  per dataset:")
    per_dataset: dict[str, dict[str, int]] = {}
    for name, group in frame.groupby("dataset", sort=True):
        count = len(group)
        raw = int(
            ((group["location_ham"] != MISSING_TOKEN) | (group["location_isic"] != MISSING_TOKEN)).sum()
        )
        usable = int((~group["location_normalized"].isin(UNUSABLE_SITE)).sum())
        per_dataset[name] = {"rows": count, "raw_site": raw, "usable_site": usable}
        print(f"    {name:<12} rows={count:>6}  raw site {raw:>6} "
              f"({100.0 * raw / count:>5.1f} %)  usable site {usable:>6} "
              f"({100.0 * usable / count:>5.1f} %)")
    print()
    summary["coverage"] = {
        "rows": total,
        "age": age,
        "sex": sex,
        "raw_site": raw_site,
        "usable_site": usable_site,
        "per_dataset": per_dataset,
    }

    # -- 2. the metadata/label confound ------------------------------------
    print("=" * 78)
    print("2. METADATA / LABEL CONFOUND")
    print("=" * 78)
    support = Counter(frame["canonical_label"])
    head_neck = Counter(frame.loc[frame["location_normalized"] == "head/neck", "canonical_label"])
    anterior = Counter(frame.loc[frame["location_normalized"] == "anterior torso", "canonical_label"])

    frame = frame.copy()
    frame["_age_num"] = pd.to_numeric(frame["age"], errors="coerce")

    print(f"  {'class':<7} {'support':>8} {'head/neck':>10} {'share':>8} "
          f"{'ant.torso':>10} {'share':>8} {'mean age':>9}")
    confound: dict[str, dict[str, float]] = {}
    for name in CLASSES:
        count = support[name]
        hn = head_neck.get(name, 0)
        at = anterior.get(name, 0)
        age_series = frame.loc[frame["canonical_label"] == name, "_age_num"]
        mean_age = float(age_series.mean())
        confound[name] = {
            "support": count,
            "head_neck": hn,
            "head_neck_share": round(100.0 * hn / count, 1),
            "anterior_torso": at,
            "anterior_torso_share": round(100.0 * at / count, 1),
            "mean_age": round(mean_age, 1),
        }
        print(
            f"  {name:<7} {count:>8} {hn:>10} {100.0 * hn / count:>7.1f} % "
            f"{at:>10} {100.0 * at / count:>7.1f} % {mean_age:>9.1f}"
        )
    print()

    print("  source dataset per class:")
    dataset_share: dict[str, dict[str, float]] = {}
    for name in CLASSES:
        group = frame[frame["canonical_label"] == name]
        counts = Counter(group["dataset"])
        total_class = len(group)
        dataset_share[name] = {
            key: round(100.0 * value / total_class, 1) for key, value in counts.items()
        }
        parts = ", ".join(
            f"{key} {value} ({100.0 * value / total_class:.1f} %)"
            for key, value in sorted(counts.items())
        )
        print(f"    {name:<7} {parts}")
    print()
    summary["confound"] = confound
    summary["dataset_share"] = dataset_share

    # -- 3. the majority-class baseline ------------------------------------
    print("=" * 78)
    print("3. MAJORITY-CLASS BASELINE")
    print("=" * 78)
    baselines: dict[str, float] = {}
    for split_name in ("train", "validation", "test"):
        group = frame[frame["split"] == split_name]
        counts = Counter(group["canonical_label"])
        share = counts.most_common(1)[0][1] / len(group)
        baselines[split_name] = round(share, 4)
        print(f"  {split_name:<11} {counts.most_common(1)[0][0]:<6} "
              f"{counts.most_common(1)[0][1]:>6} / {len(group):>6}  = {share:.4f}")
    all_counts = Counter(frame["canonical_label"])
    overall = all_counts.most_common(1)[0][1] / total
    baselines["all_manifest_rows"] = round(overall, 4)
    print(f"  {'all rows':<11} {all_counts.most_common(1)[0][0]:<6} "
          f"{all_counts.most_common(1)[0][1]:>6} / {total:>6}  = {overall:.4f}")
    print()
    summary["baselines"] = baselines

    # -- 4. the metadata-only reference predictor --------------------------
    print("=" * 78)
    print("4. METADATA-ONLY REFERENCE PREDICTOR")
    print("=" * 78)
    predictor = _metadata_only_predictor(frame)
    print(f"  estimator : {predictor['estimator']}")
    print(f"  features  : {', '.join(predictor['features'])}")
    print(f"  fit       : {predictor['fit']}")
    print(f"  accuracy  : {predictor['accuracy']:.4f}")
    print("  per-class recall:")
    for name, recall in predictor["per_class_recall"].items():
        print(f"    {name:<7} {recall:.3f}")
    print()
    summary["metadata_only_predictor"] = predictor

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary written to {OUT.relative_to(ROOT)}")
    return 0


def _metadata_only_predictor(frame: pd.DataFrame) -> dict[str, object]:
    """Fit the metadata-only reference predictor quoted in §11 item 12.

    Features: source dataset, harmonised anatomical site, age decile and sex.
    The estimator is a 300-tree random forest with a fixed seed, so the figure
    is reproducible.  The fit is **in-sample** over the whole manifest: the
    number bounds how much of the class label the metadata can explain, and is
    deliberately not presented as an out-of-sample estimate.
    """
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    work = frame.copy()
    age = pd.to_numeric(work["age"], errors="coerce")
    # Age decile: floor(age / 10), capped at 9; -1 marks a missing age.
    work["_age_decile"] = age.apply(
        lambda value: -1 if pd.isna(value) else min(int(value // 10), 9)
    ).astype(str)
    work["_sex"] = work["sex"].where(work["sex"] != MISSING_TOKEN, "<MISSING>")
    work["_dataset"] = work["dataset"]
    work["_site"] = work["location_normalized"]

    features = ["_dataset", "_site", "_age_decile", "_sex"]
    pipeline = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            features,
                        )
                    ]
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=0)),
        ]
    )
    labels = work["canonical_label"].to_numpy()
    pipeline.fit(work[features], labels)
    predicted = pipeline.predict(work[features])

    per_class: dict[str, float] = {}
    for name in CLASSES:
        mask = labels == name
        per_class[name] = round(float((predicted[mask] == name).mean()), 3)

    return {
        "estimator": "RandomForestClassifier(n_estimators=300, random_state=0)",
        "features": features,
        "fit": "in-sample over all manifest rows",
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "per_class_recall": per_class,
    }


if __name__ == "__main__":
    raise SystemExit(main())
