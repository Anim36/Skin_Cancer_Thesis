"""Create the fresh internal holdout (decision B8).

Usage
-----
::

    python scripts/create_internal_holdout.py
    python scripts/create_internal_holdout.py --holdout-ratio 0.15 --seed 20261109
    python scripts/create_internal_holdout.py --verify

What this does
==============
The V1, V2 and V3 **test** splits have already been exposed: they were used
to make architecture and hyper-parameter decisions, so any metric computed on
them is a *development* result and can no longer be presented as an
independent final evaluation.

This script therefore carves a **fresh internal holdout** out of the
**training** partition of the audited manifest, so that a final, honest
number can be reported once the model is frozen.

The procedure
-------------
1. Read the audited manifest.  It is **never modified**.
2. Keep only the rows whose audited split is ``train``.
3. Re-split those rows with the project's own **group-stratified** splitter,
   so that
   * every lesion group stays entirely inside one side of the split, and
   * the class distribution is kept close to the original.
4. Write the result to a **separate derived artifact** with **its own
   SHA-256 digest**.

The group id is ``split_group_id``, which the audited manifest derives from
the lesion identifier.  The ``patient_id`` column is empty for every row of
this dataset, so the holdout is **group-aware by lesion**, not
patient-independent.

How the holdout may be used
============================
* **Allowed**: the single final evaluation of the frozen model.
* **Not allowed**: model selection, hyper-parameter search, threshold tuning,
  early stopping, or any decision that changes the model.  Using it for any
  of those turns it into a second development split and it can no longer be
  reported as a holdout.

The script writes a ``README`` next to the artifact stating these rules, and
the artifact itself carries the digest of its source manifest so the
provenance is verifiable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.splitting import group_stratified_split  # noqa: E402

DEFAULT_MANIFEST = (
    "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv"
)
DEFAULT_OUTPUT = "data/splits/internal_holdout_v1.csv"

#: The audited manifest's documented digest.  The script refuses to run if
#: the manifest has drifted, because the holdout must be derived from the
#: audited split and not from an accidental edit.
AUDITED_MANIFEST_SHA256 = (
    "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2"
)


def sha256_of(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the fresh internal holdout (decision B8)."
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help="The audited manifest, relative to the project root.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Where the derived holdout artifact is written.",
    )
    parser.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.15,
        help="Fraction of the training partition reserved for the holdout.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261109,
        help="Seed of the split.  Changing it changes the holdout.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify the existing artifact instead of rebuilding it.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Overwrite an existing holdout artifact.  Off by default so the "
            "holdout cannot be silently re-drawn after it has been used."
        ),
    )
    return parser.parse_args()


def build_holdout(
    manifest_path: Path,
    holdout_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Derive the holdout and return it together with its provenance."""
    frame = pd.read_csv(manifest_path, keep_default_na=False, dtype=str)

    required = {
        "image_id",
        "dataset",
        "canonical_label",
        "split_group_id",
        "split",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"The manifest is missing the columns {sorted(missing)}")

    train = frame[frame["split"] == "train"].copy()
    if train.empty:
        raise ValueError("The manifest contains no training rows.")

    # The splitter stratifies on a label column; the audited manifest calls it
    # ``canonical_label``.  A copy named ``unified_label`` is added so the
    # splitter's default column name applies.
    work = train.copy()
    work["unified_label"] = work["canonical_label"]
    # The splitter keys the sample assignments by ``sample_id``; the audited
    # manifest identifies a sample by ``dataset`` + ``image_id``.
    work["sample_id"] = (
        work["dataset"].astype(str) + ":" + work["image_id"].astype(str)
    )

    ratios = {"fit": 1.0 - holdout_ratio, "holdout": holdout_ratio}
    sample_assignments, group_assignments = group_stratified_split(
        work,
        group_column="split_group_id",
        ratios=ratios,
        label_column="unified_label",
        seed=seed,
        stratify=True,
    )

    work["internal_split"] = [
        sample_assignments.get(str(sample_id), "fit")
        for sample_id in work["sample_id"]
    ]

    holdout = work[work["internal_split"] == "holdout"].copy()
    fit = work[work["internal_split"] == "fit"].copy()

    # -- integrity assertions -----------------------------------------
    if len(holdout) + len(fit) != len(train):
        raise AssertionError("The internal split lost or gained rows.")

    # No group may appear on both sides.
    fit_groups = set(fit["split_group_id"].astype(str))
    holdout_groups = set(holdout["split_group_id"].astype(str))
    shared = fit_groups & holdout_groups
    if shared:
        raise AssertionError(
            f"{len(shared)} lesion group(s) appear on both sides of the "
            "internal split, which would leak between the fit and the "
            "holdout partition."
        )

    # The holdout must be a strict subset of the original training split.
    source_splits = set(train["split"].astype(str))
    if source_splits != {"train"}:
        raise AssertionError(
            f"The holdout must come from the training partition only, but "
            f"the source contained the splits {sorted(source_splits)}."
        )

    provenance = {
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_of(manifest_path),
        "source_split": "train",
        "source_rows": int(len(train)),
        "fit_rows": int(len(fit)),
        "holdout_rows": int(len(holdout)),
        "fit_groups": int(len(fit_groups)),
        "holdout_groups": int(len(holdout_groups)),
        "seed": int(seed),
        "holdout_ratio": float(holdout_ratio),
        "group_column": "split_group_id",
        "group_semantics": "lesion",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "internal holdout",
    }

    return holdout, provenance


def _distribution(frame: pd.DataFrame, column: str = "canonical_label") -> dict:
    """Class distribution of a frame, as counts and percentages."""
    counts = frame[column].value_counts().to_dict()
    total = int(sum(counts.values()))
    return {
        "counts": {str(k): int(v) for k, v in sorted(counts.items())},
        "percentages": {
            str(k): round(100.0 * v / total, 3) for k, v in sorted(counts.items())
        }
        if total
        else {},
        "total": total,
    }


def main() -> int:
    args = _parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    print("=" * 78)
    print("FRESH INTERNAL HOLDOUT (decision B8)")
    print("=" * 78)

    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}")
        return 1

    digest = sha256_of(manifest_path)
    print(f"  manifest      : {manifest_path.name}")
    print(f"  manifest sha  : {digest}")

    if digest != AUDITED_MANIFEST_SHA256:
        print()
        print("  ERROR: the audited manifest does not match its documented")
        print("         digest. The holdout must be derived from the audited")
        print("         split, so this script refuses to run.")
        return 1
    print("  digest check  : OK (matches the documented audited digest)")

    if args.verify:
        if not output_path.exists():
            print(f"  ERROR: no holdout artifact at {output_path}")
            return 1
        artifact_digest = sha256_of(output_path)
        print(f"  artifact      : {output_path}")
        print(f"  artifact sha  : {artifact_digest}")
        print("  VERIFY: the artifact exists and has its own digest.")
        return 0

    if output_path.exists() and not args.force:
        print()
        print(f"  ERROR: {output_path} already exists.")
        print("         The holdout must not be silently re-drawn after it")
        print("         has been used. Pass --force only if you are certain")
        print("         that this is intended, and re-document the change.")
        return 1

    holdout, provenance = build_holdout(
        manifest_path, args.holdout_ratio, args.seed
    )

    # -- write the derived artifact ------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "image_path",
        "dataset",
        "image_id",
        "lesion_id",
        "patient_id",
        "canonical_label",
        "split_group_id",
        "sha256",
        "split",
        "internal_split",
    ]
    holdout_out = holdout[[c for c in columns if c in holdout.columns]].copy()
    holdout_out["split"] = "train"
    holdout_out["internal_split"] = "holdout"
    holdout_out = holdout_out.sort_values("image_id").reset_index(drop=True)
    holdout_out.to_csv(output_path, index=False)

    artifact_digest = sha256_of(output_path)

    # -- provenance sidecar -------------------------------------------
    provenance.update(
        {
            "artifact": str(output_path),
            "artifact_sha256": artifact_digest,
            "holdout_class_distribution": _distribution(holdout),
            "source_train_class_distribution": _distribution(
                pd.read_csv(manifest_path, keep_default_na=False, dtype=str).query(
                    "split == 'train'"
                )
            ),
        }
    )

    provenance_path = output_path.with_suffix(".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )

    readme_path = output_path.with_suffix(".README.md")
    readme_path.write_text(
        f"""# Internal holdout (decision B8)

**This is an INTERNAL HOLDOUT.  It is NOT external validation and it is NOT
patient-independent.**  No patient identifiers exist in this dataset; the
grouping is by **lesion**.

| Property | Value |
| --- | --- |
| Artifact | `{output_path.name}` |
| Artifact SHA-256 | `{artifact_digest}` |
| Source manifest | `{manifest_path.name}` |
| Source manifest SHA-256 | `{provenance['source_manifest_sha256']}` |
| Derived from | the `train` partition only |
| Rows | {provenance['holdout_rows']} holdout / {provenance['source_rows']} source |
| Seed | {provenance['seed']} |
| Grouping | `{provenance['group_column']}` ({provenance['group_semantics']}) |

## Rules of use

* The audited manifest is **not** modified by this artifact.
* The holdout is **reserved for the single final evaluation** of the frozen
  model.
* It must **not** be used for model selection, hyper-parameter search,
  threshold tuning, early stopping or any other decision that changes the
  model.  Doing so turns it into a second development split.
* It must **not** be inspected while the model is still being developed.
* The V1/V2/V3 test results are **exposed development results** and must be
  labelled as such wherever they appear.

## Class distribution

| Class | Count | % |
| --- | ---: | ---: |
"""
        + "\n".join(
            f"| {label} | {count} | {provenance['holdout_class_distribution']['percentages'][label]:.2f} |"
            for label, count in provenance["holdout_class_distribution"][
                "counts"
            ].items()
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(f"  holdout rows    : {provenance['holdout_rows']}")
    print(f"  fit rows        : {provenance['fit_rows']}")
    print(f"  holdout groups  : {provenance['holdout_groups']}")
    print(f"  artifact        : {output_path}")
    print(f"  artifact sha256 : {artifact_digest}")
    print(f"  provenance      : {provenance_path}")
    print(f"  readme          : {readme_path}")
    print()
    print("  The audited manifest was NOT modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
