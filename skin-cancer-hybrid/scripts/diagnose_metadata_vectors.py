"""Characterise the metadata vectors that the encoder produces oddly.

The audit found 74 validation and 63 test samples whose encoded metadata
vector does not satisfy ``sum > 0``.  This script determines WHY, because a
NaN in the metadata vector would make the model's logits NaN and would
silently destroy the evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)


def main() -> int:
    import numpy as np

    from utils.config import load_config
    from data.pipeline import prepare_data_from_audited_manifest
    from data.metadata_join import record_has_metadata

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))
    encoder = prepared.metadata_encoder

    print("=" * 78)
    print("FITTED NUMERICAL STATISTICS")
    print("=" * 78)
    print(f"  medians : {encoder.numerical_medians}")
    print(f"  means   : {encoder.numerical_means}")
    print(f"  stds    : {encoder.numerical_stds}")
    for name, value in encoder.numerical_medians.items():
        print(f"  median[{name}] is finite: {np.isfinite(value)}")
    for name, value in encoder.numerical_stds.items():
        print(f"  std[{name}] is finite: {np.isfinite(value)}")

    for split_name in ("val", "test"):
        frame = {"val": prepared.val_frame, "test": prepared.test_frame}[split_name]
        records = [
            json.loads(raw) if isinstance(raw, str) and raw else {}
            for raw in frame["metadata"].tolist()
        ]
        vectors = encoder.transform_batch(records)

        sums = vectors.sum(axis=1)
        nonfinite_rows = int((~np.isfinite(vectors).all(axis=1)).sum())
        nonpositive_rows = int((~np.isfinite(sums) | (sums <= 0)).sum())
        exact_zero = int((sums == 0.0).sum())

        print()
        print("=" * 78)
        print(f"{split_name}: n={len(records)}")
        print("=" * 78)
        print(f"  rows with a non-finite vector : {nonfinite_rows}")
        print(f"  rows with sum <= 0 or NaN      : {nonpositive_rows}")
        print(f"  rows with sum exactly 0.0      : {exact_zero}")
        print(f"  min finite sum                 : "
              f"{np.nanmin(sums[np.isfinite(sums)]) if np.isfinite(sums).any() else 'n/a'}")
        print(f"  explicit has_metadata==False   : "
              f"{sum(1 for r in records if not record_has_metadata(r))}")

        # Which records are affected, and what do they look like?
        bad = [i for i in range(len(records))
               if not np.isfinite(sums[i]) or sums[i] <= 0]
        print(f"  affected records: {len(bad)}")
        for i in bad[:5]:
            record = records[i]
            vector = vectors[i]
            print(f"    record : {record}")
            print(f"    vector : {vector}")
            print(f"    finite : {bool(np.isfinite(vector).all())}  "
                  f"sum={float(sums[i])}")
            print()

        # Do the affected records have a usable age?
        ages = [records[i].get("age") for i in bad]
        print(f"  ages of the affected records (first 8): {ages[:8]}")
        missing_age = sum(
            1 for i in bad
            if str(records[i].get("age", "")).strip() in {"", "nan", "None", "<MISSING>"}
        )
        print(f"  affected records with a missing age: {missing_age}/{len(bad)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
