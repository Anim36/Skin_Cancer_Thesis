"""Measure the CPU-side data-pipeline throughput.

The one-epoch smoke test took 2452 s for 15024 training images = 6.13
img/s, while the GPU-only probes predicted 24.0 img/s for the same
model/precision/batch configuration.  The gap must be the CPU data
pipeline: JPEG decode + DullRazor hair removal + CLAHE + denoise +
augmentation, per image, on 4 physical cores.

This script measures the pipeline stages IN ISOLATION, on real images
from the audited manifest, so the bottleneck can be attributed precisely.
It trains nothing and writes nothing.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

OVERRIDES = [
    "hybrid.use_segmentation=true",
    "hybrid.unet_checkpoint=runs/unet_20261111-234503/checkpoints/best.pth",
    "training.batch_size=8",
    "hardware.num_workers=4",
]

MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)


def main() -> int:
    import numpy as np

    from utils.config import load_config

    config = load_config(
        ROOT / "configs" / "default.yaml", overrides=OVERRIDES, root=ROOT
    )

    from data.pipeline import prepare_data_from_audited_manifest
    from data.datasets import SkinCancerDataset

    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))
    frame = prepared.train_frame

    from data.preprocessing import PreprocessConfig
    from data.augmentation import AugmentationConfig

    pre_config = PreprocessConfig.from_config(config)
    aug_config = AugmentationConfig.from_config(config)

    print("=" * 78)
    print("A. SINGLE-PROCESS COST OF ONE SAMPLE")
    print("=" * 78)

    # -- raw decode only ----------------------------------------------
    raw_dataset = SkinCancerDataset(
        frame.head(200),
        preprocess_config=pre_config,
        augmentation_config=aug_config,
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )
    # A decode-only variant: bypass the pipeline by reading the files.
    paths = [str(row["image_path"]) for _, row in frame.head(200).iterrows()]

    from PIL import Image

    start = time.time()
    for path in paths:
        with Image.open(path) as handle:
            handle.convert("RGB").load()
    decode_ms = (time.time() - start) * 1000.0 / len(paths)
    print(f"  raw JPEG decode                 : {decode_ms:8.2f} ms/image")

    # -- the full deterministic pipeline (no augmentation) -------------
    start = time.time()
    for index in range(200):
        raw_dataset[index]
    pipeline_ms = (time.time() - start) * 1000.0 / 200
    print(f"  + hair removal, CLAHE, denoise,")
    print(f"    normalisation, resize         : {pipeline_ms:8.2f} ms/image")

    # -- the full train-time pipeline (with augmentation) --------------
    train_dataset = SkinCancerDataset(
        frame.head(200),
        preprocess_config=pre_config,
        augmentation_config=aug_config,
        train=True,
        metadata_encoder=prepared.metadata_encoder,
    )
    start = time.time()
    for index in range(200):
        train_dataset[index]
    train_ms = (time.time() - start) * 1000.0 / 200
    print(f"  + augmentation                   : {train_ms:8.2f} ms/image")
    print(f"    (augmentation adds {train_ms - pipeline_ms:.2f} ms)")

    print()
    print("=" * 78)
    print("B. WHAT ONE EPOCH COSTS ON THIS CPU")
    print("=" * 78)

    n_images = len(frame)
    workers = 4
    cores = 4

    single_core_seconds = n_images * train_ms / 1000.0
    print(f"  train images per epoch          : {n_images:,}")
    print(f"  CPU work per image              : {train_ms:.2f} ms")
    print(f"  total CPU work, 1 core          : {single_core_seconds / 60:.1f} min")
    print()
    print(f"  with {workers} dataloader workers on {cores} physical cores,")
    print(f"  the pipeline floor is           : "
          f"{single_core_seconds / workers / 60:.1f} min")
    print(f"  the GPU floor (24.0 img/s)      : "
          f"{n_images / 24.0 / 60:.1f} min")
    print()
    print("  the pipeline is the bottleneck when the workers cannot keep up.")

    print()
    print("=" * 78)
    print("C. MEASURED DATALOADER THROUGHPUT (4 workers)")
    print("=" * 78)

    from data.pipeline import build_dataloaders

    loader, _, _ = build_dataloaders(prepared, config)
    print(f"  batch size {loader.batch_size}, workers {loader.num_workers}")

    # Time a fixed number of batches, discarding the first (worker warm-up).
    probe_batches = 60
    iterator = iter(loader)
    next(iterator)  # warm-up: spin up the workers

    start = time.time()
    seen = 0
    for _ in range(probe_batches):
        batch = next(iterator)
        seen += batch["image"].shape[0]
    elapsed = time.time() - start

    rate = seen / elapsed
    epoch_seconds = n_images / rate
    print()
    print(f"  {seen} images in {elapsed:.1f} s")
    print(f"  measured loader throughput      : {rate:8.2f} img/s")
    print(f"  implied epoch time              : {epoch_seconds / 60:8.1f} min")
    print()
    print(f"  OBSERVED in the smoke test      : 2452 s = 40.9 min")
    print(f"                                  ({n_images / 2452.3:.2f} img/s)")

    print()
    print("=" * 78)
    print("D. PROJECTION TO 50 EPOCHS")
    print("=" * 78)

    for workers in (4, 6, 8):
        # measure with the current worker count only; extrapolate the
        # others from the measured single-process cost.
        ideal = single_core_seconds / workers
        gpu = n_images / 24.0
        best = max(ideal, gpu)
        print(f"  {workers} workers: pipeline floor {ideal / 60:6.1f} min, "
              f"GPU floor {gpu / 60:6.1f} min -> epoch {best / 60:6.1f} min "
              f"-> 50 epochs {best * 50 / 3600:6.1f} h")

    print()
    print(f"  at the MEASURED rate of {rate:.2f} img/s:")
    print(f"    epoch {n_images / rate / 60:.1f} min -> "
          f"50 epochs {n_images / rate * 50 / 3600:.1f} h")

    return 0


if __name__ == "__main__":
    sys.exit(main())
