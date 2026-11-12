"""Create the reproducible ISIC 2018 Task 1 segmentation split.

Usage
-----
::

    python scripts/create_segmentation_split.py
    python scripts/create_segmentation_split.py --verify
    python scripts/create_segmentation_split.py --val-ratio 0.15 --seed 20261110

What this does
==============
The U-Net segmenter is trained on the **ISIC 2018 Task 1** lesion masks.
This script derives a **reproducible train/validation split** for that
segmenter and writes it as a separate derived artifact with its own
SHA-256 digest, next to the existing classification split artifacts.

The audited classification manifest is **never modified**.

Leakage prevention
==================
Three independent leakage paths are closed:

1. **Near-duplicate images.**  The project's perceptual-hash inventory
   (``reports/dataset_inspection/image_phash_inventory.csv``) covers every
   Task 1 image.  Images that share a perceptual hash are visually
   near-identical, so they are placed in the *same* split.  The grouping is
   carried by ``phash_group_id``.

2. **Shared lesion.**  ISIC 2019 ships a ``lesion_id`` for every image, and
   the Task 1 images are a subset of the ISIC 2019 corpus.  Every Task 1
   image is therefore given its ISIC 2019 ``lesion_id`` when one exists, and
   the whole lesion stays inside one split.

3. **Cross-corpus overlap with the classifier.**  772 Task 1 images are
   byte-identical to ISIC 2019 images that the *classifier* is trained and
   evaluated on.  Those images are flagged (``in_classification_manifest``)
   so that the thesis can state the overlap exactly.  The reserved internal
   holdout is checked separately and is **not** touched by this script.

No classification label is ever used as a segmentation mask: the masks come
exclusively from the official ISIC 2018 Task 1 ground-truth PNGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = "data/splits/segmentation_split_v1.csv"
DEFAULT_PHASH_INVENTORY = (
    "reports/dataset_inspection/image_phash_inventory.csv"
)
DEFAULT_CLASSIFICATION_MANIFEST = (
    "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv"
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
        description="Create the reproducible ISIC 2018 Task 1 segmentation split."
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help="Where the derived split artifact is written.",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.15,
        help="Fraction of the images reserved for validation.",
    )
    parser.add_argument(
        "--seed", type=int, default=20261110,
        help="Seed of the split.  Changing it changes the split.",
    )
    parser.add_argument(
        "--phash-inventory", default=DEFAULT_PHASH_INVENTORY,
        help="Perceptual-hash inventory used for the duplicate grouping.",
    )
    parser.add_argument(
        "--classification-manifest", default=DEFAULT_CLASSIFICATION_MANIFEST,
        help="Audited manifest, used only to flag the cross-corpus overlap.",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Only verify the existing artifact instead of rebuilding it.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing artifact.",
    )
    return parser.parse_args()


def _load_phash_groups(inventory_path: Path, image_ids: set[str]) -> dict[str, str]:
    """Map every image id onto a perceptual-hash group id.

    Images that share a perceptual hash are near-duplicates of each other
    and must not be separated by the split.
    """
    inventory = pd.read_csv(inventory_path, low_memory=False)
    name_column = next(
        c for c in ("image_name", "image_id", "image") if c in inventory.columns
    )
    phash_column = next(
        c for c in ("phash", "perceptual_hash") if c in inventory.columns
    )

    by_phash: dict[str, list[str]] = defaultdict(list)
    for _, row in inventory.iterrows():
        stem = Path(str(row[name_column])).stem
        if stem in image_ids:
            by_phash[str(row[phash_column])].append(stem)

    groups: dict[str, str] = {}
    for phash, members in by_phash.items():
        group_id = f"phash:{phash}"
        for member in members:
            groups[member] = group_id
    return groups


def _load_lesion_ids(metadata_path: Path) -> dict[str, str]:
    """Map an ISIC 2019 image id onto its lesion id, when it has one."""
    if not metadata_path.exists():
        return {}
    metadata = pd.read_csv(
        metadata_path, keep_default_na=False, dtype=str
    ).rename(columns={"image": "image_id"})
    mapping: dict[str, str] = {}
    for _, row in metadata.iterrows():
        lesion = str(row.get("lesion_id", "")).strip()
        if lesion and lesion.lower() not in {"nan", "none", "null"}:
            mapping[str(row["image_id"])] = lesion
    return mapping


def build_split(
    output_path: Path,
    val_ratio: float,
    seed: int,
    phash_inventory_path: Path,
    classification_manifest_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Build the segmentation split and return it with its provenance."""
    from data.loaders.isic2018 import ISIC2018Loader

    raw_dir = ROOT / "data" / "raw" / "isic2018"
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"ISIC 2018 not found at {raw_dir}.  See DATASET_GUIDE.md."
        )

    loader = ISIC2018Loader(root=raw_dir)
    pairs = loader.build_segmentation_pairs()
    if pairs.empty:
        raise RuntimeError("No image/mask pairs were found.")

    frame = pairs.copy()
    frame["image_id"] = frame["image_id"].astype(str)

    # -- group 1: perceptual hash (near-duplicate images) ---------------
    phash_groups = _load_phash_groups(phash_inventory_path, set(frame["image_id"]))
    missing_phash = [
        image_id for image_id in frame["image_id"] if image_id not in phash_groups
    ]
    if missing_phash:
        raise RuntimeError(
            f"{len(missing_phash)} Task 1 image(s) are absent from the "
            "perceptual-hash inventory, so the duplicate grouping cannot be "
            f"complete (first: {missing_phash[0]})."
        )
    frame["phash_group_id"] = frame["image_id"].map(phash_groups)

    # -- group 2: lesion id (shared lesion across ISIC 2019) ------------
    lesion_ids = _load_lesion_ids(
        ROOT / "data" / "raw" / "isic2019" / "ISIC_2019_Training_Metadata.csv"
    )
    frame["lesion_id"] = [
        lesion_ids.get(image_id, "") for image_id in frame["image_id"]
    ]

    # The effective group is the phash group; a lesion that spans several
    # phash groups must still stay together, so the lesion id - when it
    # exists - is merged into the phash group.
    #
    # The union-find is implemented with a simple label propagation, because
    # the number of groups is small.
    parent: dict[str, str] = {
        group: group for group in set(frame["phash_group_id"])
    }

    def _find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def _union(left: str, right: str) -> None:
        left_root, right_root = _find(left), _find(right)
        if left_root != right_root:
            # Keep the lexicographically smaller root so the result does not
            # depend on the iteration order.
            if right_root < left_root:
                left_root, right_root = right_root, left_root
            parent[right_root] = left_root

    by_lesion: dict[str, list[str]] = defaultdict(list)
    for _, row in frame.iterrows():
        if row["lesion_id"]:
            by_lesion[str(row["lesion_id"])].append(str(row["phash_group_id"]))
    for groups in by_lesion.values():
        first = groups[0]
        for other in groups[1:]:
            _union(first, other)

    frame["split_group_id"] = [
        f"seg:{_find(str(group))}" for group in frame["phash_group_id"]
    ]

    # -- the cross-corpus overlap with the classifier -------------------
    if classification_manifest_path.exists():
        manifest = pd.read_csv(
            classification_manifest_path, low_memory=False
        )
        manifest_hashes = set(manifest["sha256"].astype(str))
        frame["sha256"] = [sha256_of(Path(path)) for path in frame["image_path"]]
        frame["in_classification_manifest"] = [
            digest in manifest_hashes for digest in frame["sha256"]
        ]
    else:
        frame["sha256"] = [sha256_of(Path(path)) for path in frame["image_path"]]
        frame["in_classification_manifest"] = False

    # -- the split ------------------------------------------------------
    # A plain seeded permutation of the *groups*, not of the images: the
    # whole group moves to one side, which is what prevents the leakage.
    import numpy as np

    rng = np.random.default_rng(seed)
    groups = sorted(set(frame["split_group_id"]))
    shuffled = list(rng.permutation(groups))

    # The split is assigned group by group until the validation target is
    # reached; the remainder goes to the training side.
    group_sizes = frame["split_group_id"].value_counts().to_dict()
    target = int(round(len(frame) * val_ratio))

    validation_groups: set[str] = set()
    accumulated = 0
    for group in shuffled:
        if accumulated >= target:
            break
        validation_groups.add(group)
        accumulated += int(group_sizes[group])

    frame["split"] = [
        "val" if group in validation_groups else "train"
        for group in frame["split_group_id"]
    ]

    # -- integrity assertions -----------------------------------------
    if len(frame) != len(pairs):
        raise AssertionError("The split lost or gained rows.")
    if set(frame["split"].unique()) - {"train", "val"}:
        raise AssertionError("The split produced an unexpected split name.")

    train_groups = set(frame[frame["split"] == "train"]["split_group_id"])
    val_groups = set(frame[frame["split"] == "val"]["split_group_id"])
    shared = train_groups & val_groups
    if shared:
        raise AssertionError(
            f"{len(shared)} group(s) appear on both sides of the split, which "
            "would leak between the training and the validation partition."
        )

    provenance = {
        "artifact": str(output_path),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "ISIC 2018 Task 1 segmentation split",
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "source": "ISIC 2018 Task 1-2 Training Input + Task 1 Ground Truth",
        "n_images": int(len(frame)),
        "n_train": int((frame["split"] == "train").sum()),
        "n_val": int((frame["split"] == "val").sum()),
        "n_groups": int(len(groups)),
        "n_train_groups": int(len(train_groups)),
        "n_val_groups": int(len(val_groups)),
        "n_phash_groups": int(len(set(frame["phash_group_id"]))),
        "n_multi_image_phash_groups": int(
            sum(1 for _, count in frame["phash_group_id"].value_counts().items() if count > 1)
        ),
        "n_images_with_lesion_id": int((frame["lesion_id"] != "").sum()),
        "n_distinct_lesions": int(len({v for v in frame["lesion_id"] if v})),
        "n_images_in_classification_manifest": int(
            frame["in_classification_manifest"].sum()
        ),
        "grouping": "perceptual hash, merged by lesion id where one exists",
        "phash_inventory": str(phash_inventory_path),
        "phash_inventory_sha256": sha256_of(phash_inventory_path),
        "classification_manifest": str(classification_manifest_path),
        "classification_manifest_sha256": (
            sha256_of(classification_manifest_path)
            if classification_manifest_path.exists()
            else ""
        ),
    }

    return frame, provenance


def main() -> int:
    args = _parse_args()

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    inventory_path = Path(args.phash_inventory)
    if not inventory_path.is_absolute():
        inventory_path = ROOT / inventory_path
    manifest_path = Path(args.classification_manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path

    print("=" * 78)
    print("ISIC 2018 TASK 1 SEGMENTATION SPLIT")
    print("=" * 78)

    if args.verify:
        if not output_path.exists():
            print(f"  ERROR: no artifact at {output_path}")
            return 1
        print(f"  artifact      : {output_path}")
        print(f"  artifact sha  : {sha256_of(output_path)}")
        sidecar = output_path.with_suffix(".provenance.json")
        if sidecar.exists():
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            print(f"  provenance    : {sidecar}")
            print(f"  train / val   : {provenance['n_train']} / {provenance['n_val']}")
        print("  VERIFY: the artifact exists and has its own digest.")
        return 0

    if output_path.exists() and not args.force:
        print()
        print(f"  ERROR: {output_path} already exists.")
        print("         Pass --force to rebuild it deliberately.")
        return 1

    frame, provenance = build_split(
        output_path,
        args.val_ratio,
        args.seed,
        inventory_path,
        manifest_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "image_path",
        "mask_path",
        "image_id",
        "sha256",
        "split",
        "split_group_id",
        "phash_group_id",
        "lesion_id",
        "in_classification_manifest",
    ]
    artifact = frame[[c for c in columns if c in frame.columns]].copy()
    artifact = artifact.sort_values("image_id").reset_index(drop=True)
    artifact.to_csv(output_path, index=False)

    provenance["artifact_sha256"] = sha256_of(output_path)
    sidecar = output_path.with_suffix(".provenance.json")
    sidecar.write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )

    print()
    for key in (
        "n_images",
        "n_train",
        "n_val",
        "n_groups",
        "n_phash_groups",
        "n_multi_image_phash_groups",
        "n_images_with_lesion_id",
        "n_images_in_classification_manifest",
    ):
        print(f"  {key:38s} : {provenance[key]}")
    print(f"  {'artifact':38s} : {output_path}")
    print(f"  {'artifact sha256':38s} : {provenance['artifact_sha256']}")
    print(f"  {'provenance':38s} : {sidecar}")
    print()
    print("  The audited classification manifest was NOT modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
