
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports" / "dataset_inspection"

SOURCE = BASE / "master_dataset_manifest_ak_mapping_v3.csv"
OUTPUT = BASE / "master_dataset_manifest_split_v3.csv"
AUDIT = BASE / "grouped_split_audit_v3.csv"
PROVENANCE = BASE / "grouped_split_v3.provenance.json"

SEED = 42
EXPECTED_CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

REQUIRED = [
    "image_path",
    "dataset",
    "image_id",
    "canonical_label",
    "sha256",
    "split_group_id",
    "effective_split_group_id",
    "training_eligible",
    "review_status",
]


def stop(message):
    raise SystemExit(f"\nPREFLIGHT FAILED: {message}")


def main():
    for path in [SOURCE]:
        if not path.is_file():
            stop(f"Source file not found: {path}")

    # Never overwrite previous results.
    for path in [OUTPUT, AUDIT, PROVENANCE]:
        if path.exists():
            stop(f"Output already exists; preserving it: {path}")

    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    df = df.reset_index(drop=True)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        stop(f"Missing columns: {missing}")

    for col in REQUIRED:
        df[col] = df[col].astype(str).str.strip()

    # Exclude review-required and otherwise ineligible rows.
    eligible = df[
        df["training_eligible"].str.lower().isin(["true", "1"])
        & (df["review_status"] == "OK")
    ].copy()

    excluded = df.loc[~df.index.isin(eligible.index)].copy()

    if len(eligible) == 0:
        stop("No training-eligible rows found.")

    if set(eligible["canonical_label"]) != set(EXPECTED_CLASSES):
        stop("Eligible manifest does not contain exactly the expected classes.")

    for col in [
        "image_id",
        "canonical_label",
        "sha256",
        "effective_split_group_id",
    ]:
        if eligible[col].eq("").any():
            stop(f"Empty values found in {col}.")

    if eligible["image_id"].duplicated().any():
        stop("Duplicate image IDs found.")

    # Every effective group must have exactly one class.
    group_label_counts = (
        eligible.groupby("effective_split_group_id")["canonical_label"].nunique()
    )
    if (group_label_counts != 1).any():
        stop("An effective group contains multiple labels.")

    # Every identical SHA must belong to one effective group.
    sha_group_counts = (
        eligible.groupby("sha256")["effective_split_group_id"].nunique()
    )
    if (sha_group_counts > 1).any():
        stop("Identical SHA256 values occur across different effective groups.")

    # StratifiedGroupKFold requires enough independent groups per class.
    groups_per_class = (
        eligible.groupby("canonical_label")["effective_split_group_id"].nunique()
    )

    print("\nIndependent groups per class:")
    print(groups_per_class.to_string())

    if (groups_per_class < 10).any():
        stop(
            "At least one class has fewer than 10 independent groups. "
            "Review split strategy before proceeding."
        )

    y = eligible["canonical_label"].to_numpy()
    groups = eligible["effective_split_group_id"].to_numpy()
    X = np.zeros((len(eligible), 1))

    # Stage 1: approximately 70% train, 30% temporary.
    outer = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=SEED,
    )

    fold_ids = np.full(len(eligible), -1, dtype=int)

    for fold, (_, held_out_idx) in enumerate(outer.split(X, y, groups)):
        fold_ids[held_out_idx] = fold

    if (fold_ids < 0).any():
        stop("Some rows were not assigned to an outer fold.")

    train_df = eligible.loc[fold_ids >= 3].copy()
    temp_df = eligible.loc[fold_ids < 3].copy()

    # Stage 2: divide temporary 30% into validation and test.
    inner = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=SEED,
    )

    temp_y = temp_df["canonical_label"].to_numpy()
    temp_groups = temp_df["effective_split_group_id"].to_numpy()
    temp_X = np.zeros((len(temp_df), 1))

    val_idx, test_idx = next(inner.split(temp_X, temp_y, temp_groups))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    result = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True,
    )

    # Every eligible record must appear exactly once.
    if len(result) != len(eligible):
        stop("Eligible record count changed during splitting.")

    if result["image_id"].duplicated().any():
        stop("Duplicate image IDs after splitting.")

    if result["split"].eq("").any():
        stop("Unassigned split found.")

    # Group and SHA leakage checks.
    group_sets = {
        name: set(part["effective_split_group_id"])
        for name, part in result.groupby("split")
    }

    sha_sets = {
        name: set(part["sha256"])
        for name, part in result.groupby("split")
    }

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for a, b in pairs:
        if group_sets[a] & group_sets[b]:
            stop(f"Effective group leakage: {a} vs {b}")

        if sha_sets[a] & sha_sets[b]:
            stop(f"SHA256 leakage: {a} vs {b}")

    # All seven classes must be present in all three splits.
    class_table = pd.crosstab(
        result["canonical_label"],
        result["split"],
    ).reindex(
        index=EXPECTED_CLASSES,
        columns=["train", "validation", "test"],
        fill_value=0,
    )

    if (class_table == 0).any().any():
        stop("At least one class is missing from a split.")

    # Confirm review-required rows were not included.
    if len(result) != len(df) - len(excluded):
        stop("Excluded-row accounting mismatch.")

    # Build audit table.
    audit_rows = []

    for split_name, part in result.groupby("split"):
        audit_rows.append({
            "split": split_name,
            "images": len(part),
            "unique_effective_groups": part["effective_split_group_id"].nunique(),
            "unique_sha256": part["sha256"].nunique(),
            "datasets": "|".join(sorted(part["dataset"].unique())),
        })

    audit = pd.DataFrame(audit_rows)

    # Save only after all validation checks pass.
    result.to_csv(OUTPUT, index=False)
    audit.to_csv(AUDIT, index=False)

    provenance = {
        "source": str(SOURCE.relative_to(ROOT)),
        "output": str(OUTPUT.relative_to(ROOT)),
        "audit": str(AUDIT.relative_to(ROOT)),
        "seed": SEED,
        "method": "StratifiedGroupKFold",
        "outer_folds": 10,
        "inner_folds": 2,
        "target_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "group_column": "effective_split_group_id",
        "duplicate_policy": (
            "Identical SHA256 rows are retained only when they belong "
            "to the same effective group and the same split."
        ),
        "eligible_rows": len(eligible),
        "excluded_rows": len(excluded),
        "classes": EXPECTED_CLASSES,
        "sha256_source_file": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "group_leakage_checks": "PASS",
        "sha256_leakage_checks": "PASS",
        "class_presence_checks": "PASS",
    }

    PROVENANCE.write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("V3 GROUPED SPLIT SUMMARY")
    print("=" * 65)

    print("\nRows:", len(result))
    print("Excluded rows:", len(excluded))

    print("\nSplit distribution:")
    print(
        result.groupby("split").agg(
            images=("image_id", "size"),
            groups=("effective_split_group_id", "nunique"),
        ).to_string()
    )

    print("\nSplit percentages:")
    print((result["split"].value_counts(normalize=True) * 100).round(2))

    print("\nClass distribution:")
    print(class_table.to_string())

    print("\nDataset distribution:")
    print(pd.crosstab(result["dataset"], result["split"]).to_string())

    print("\nLeakage checks:")
    for a, b in pairs:
        print(
            f"{a}/{b}: group overlap={len(group_sets[a] & group_sets[b])}, "
            f"SHA overlap={len(sha_sets[a] & sha_sets[b])}"
        )

    print("\nSaved:")
    print(OUTPUT)
    print(AUDIT)
    print(PROVENANCE)
    print("\nSPLIT BUILD COMPLETE.")


if __name__ == "__main__":
    main()
