"""Measure the true metadata coverage of the training split.

The pre-flight check that failed sampled only the FIRST batch, which
happened to contain only metadata-bearing samples.  This measures the
coverage over the WHOLE training split, which is the number that matters.

Read-only.  Nothing is written.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.metadata_join import record_has_metadata  # noqa: E402
from utils.config import load_config  # noqa: E402

OVERRIDES = [
    "hybrid.use_segmentation=true",
    "hybrid.unet_checkpoint=runs/unet_20261111-234503/checkpoints/best.pth",
    "training.batch_size=8",
    "training.gradient_accumulation_steps=2",
    "training.amp=true",
    "hardware.device=cuda",
    "hardware.num_workers=4",
    "training.epochs=1",
]

MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)


def main() -> int:
    from data.pipeline import prepare_data_from_audited_manifest

    config = load_config(
        ROOT / "configs" / "default.yaml", overrides=OVERRIDES, root=ROOT
    )
    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))

    frame = prepared.train_frame
    print("=" * 78)
    print("METADATA COVERAGE OF THE FULL TRAINING SPLIT")
    print("=" * 78)
    print(f"train rows : {len(frame)}")
    print(f"columns    : {sorted(frame.columns)}")

    has_column = "metadata" in frame.columns
    print(f"has a 'metadata' column : {has_column}")

    if not has_column:
        print()
        print("  The audited manifest carries NO metadata column; the metadata is")
        print("  joined at runtime by data/metadata_join.py.")
        return 1

    # The joined manifest frame already carries an explicit `has_metadata`
    # column, computed by data/metadata_join.py from the RAW record.
    if "has_metadata" in frame.columns:
        raw = frame["has_metadata"]
        flags = [
            str(value).strip().lower() in {"true", "1"}
            for value in raw.tolist()
        ]
    else:
        flags = []
        for value in frame["metadata"].tolist():
            record = (
                json.loads(value)
                if isinstance(value, str) and value
                else (value or {})
            )
            flags.append(record_has_metadata(record))

    present = sum(1 for f in flags if f)
    absent = len(flags) - present

    print()
    print(f"  samples WITH metadata    : {present} / {len(flags)} "
          f"({100.0 * present / max(1, len(flags)):.2f} %)")
    print(f"  samples WITHOUT metadata : {absent} / {len(flags)} "
          f"({100.0 * absent / max(1, len(flags)):.2f} %)")

    # -- per dataset ----------------------------------------------------
    print()
    print("  per dataset:")
    per_dataset: dict[str, Counter] = {}
    for (_, row), flag in zip(frame.iterrows(), flags):
        name = str(row.get("dataset", "?"))
        bucket = per_dataset.setdefault(name, Counter())
        bucket["present" if flag else "absent"] += 1
    for name in sorted(per_dataset):
        bucket = per_dataset[name]
        total = bucket["present"] + bucket["absent"]
        print(f"    {name:12s} present={bucket['present']:6d} "
              f"absent={bucket['absent']:6d} "
              f"({100.0 * bucket['present'] / max(1, total):.2f} % present)")

    # -- per class ------------------------------------------------------
    print()
    print("  per class (present / total):")
    per_class: dict[int, Counter] = {}
    for (_, row), flag in zip(frame.iterrows(), flags):
        key = int(row.get("class_index", -1))
        bucket = per_class.setdefault(key, Counter())
        bucket["present" if flag else "absent"] += 1
    for key in sorted(per_class):
        bucket = per_class[key]
        total = bucket["present"] + bucket["absent"]
        print(f"    class {key}: {bucket['present']:6d} / {total:6d}")

    print()
    print("=" * 78)
    print("CONCLUSION")
    print("=" * 78)
    if absent == 0:
        print("  Every training sample carries real clinical metadata.")
        print("  The learned missing-metadata embedding therefore has NO work to")
        print("  do on THIS split: the metadata branch is fully populated.")
        print("  This is a property of the audited split (it is built from")
        print("  HAM10000 and ISIC 2019, both of which ship clinical fields),")
        print("  NOT a defect. The missing-metadata path stays correct and is")
        print("  covered by the unit tests.")
    else:
        print(f"  {absent} training samples lack clinical metadata, so the")
        print("  learned missing-metadata embedding IS exercised in training.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
