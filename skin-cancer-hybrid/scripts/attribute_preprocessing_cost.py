"""Attribute the CPU preprocessing cost to its stages.

The smoke test ran at 6.13 img/s while the GPU could do 24.0 img/s, so the
CPU pipeline is the bottleneck.  This measures the per-stage cost on real
images so the cheapest remedy can be chosen:

  * hair removal (DullRazor) is the known-expensive stage;
  * CLAHE and denoising are cheap OpenCV calls;
  * augmentation is applied per epoch, so it CANNOT be cached away.

It also measures the loader throughput with hair removal disabled, purely to
size the caching payoff.  Hair removal is part of the audited method, so
this is a measurement, not a proposal to change the method.

Trains nothing; writes nothing.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)
UNET = "runs/unet_20261111-234503/checkpoints/best.pth"
N_TRAIN = 15024
PROBE_BATCHES = 40


def build_config(workers: int, hair_removal: bool):
    from utils.config import load_config

    overrides = [
        "hybrid.use_segmentation=true",
        f"hybrid.unet_checkpoint={UNET}",
        "training.batch_size=8",
        "training.gradient_accumulation_steps=2",
        "training.amp=true",
        "hardware.device=cuda",
        f"hardware.num_workers={workers}",
        f"preprocessing.hair_removal={str(hair_removal).lower()}",
    ]
    return load_config(
        ROOT / "configs" / "default.yaml", overrides=overrides, root=ROOT
    )


def loader_rate(prepared, config) -> float:
    from data.pipeline import build_dataloaders

    loader, _, _ = build_dataloaders(prepared, config)
    iterator = iter(loader)
    next(iterator)
    start = time.time()
    seen = 0
    for _ in range(PROBE_BATCHES):
        batch = next(iterator)
        seen += batch["image"].shape[0]
    elapsed = time.time() - start
    del loader, iterator
    return seen / elapsed


def main() -> int:
    from utils.config import load_config

    base = build_config(6, True)
    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(base, str(MANIFEST))

    print("=" * 78)
    print("1. STAGE COST ON REAL IMAGES (single process)")
    print("=" * 78)

    from data.datasets import SkinCancerDataset
    from data.preprocessing import PreprocessConfig
    from data.augmentation import AugmentationConfig

    frame = prepared.train_frame.head(120)
    paths = [str(row["image_path"]) for _, row in frame.iterrows()]

    from PIL import Image

    start = time.time()
    for path in paths:
        with Image.open(path) as handle:
            handle.convert("RGB").load()
    decode_ms = (time.time() - start) * 1000.0 / len(paths)
    print(f"  JPEG decode                         : {decode_ms:8.2f} ms")

    for hair in (True, False):
        pre_config = PreprocessConfig.from_config(base)
        pre_config.hair_removal = hair
        dataset = SkinCancerDataset(
            frame,
            preprocess_config=pre_config,
            augmentation_config=AugmentationConfig.from_config(base),
            train=False,
            metadata_encoder=prepared.metadata_encoder,
        )
        start = time.time()
        for index in range(len(frame)):
            dataset[index]
        total_ms = (time.time() - start) * 1000.0 / len(frame)
        label = "WITH" if hair else "WITHOUT"
        print(f"  full deterministic pipeline {label:7s} hair removal : "
              f"{total_ms:8.2f} ms")

    train_config = PreprocessConfig.from_config(base)
    dataset = SkinCancerDataset(
        frame,
        preprocess_config=train_config,
        augmentation_config=AugmentationConfig.from_config(base),
        train=True,
        metadata_encoder=prepared.metadata_encoder,
    )
    start = time.time()
    for index in range(len(frame)):
        dataset[index]
    train_ms = (time.time() - start) * 1000.0 / len(frame)
    print(f"  train-time pipeline (with augment)  : {train_ms:8.2f} ms")
    print(f"    augmentation adds {train_ms - total_ms:+.2f} ms")

    print()
    print("=" * 78)
    print("2. LOADER THROUGHPUT vs HAIR REMOVAL (6 workers)")
    print("=" * 78)

    with_hair = loader_rate(prepared, build_config(6, True))
    without_hair = loader_rate(prepared, build_config(6, False))

    for label, rate in (("hair removal ON ", with_hair),
                        ("hair removal OFF", without_hair)):
        print(f"  {label}: {rate:6.2f} img/s  ->  epoch "
              f"{N_TRAIN / rate / 60:5.1f} min  ->  50 epochs "
              f"{N_TRAIN / rate * 50 / 3600:5.1f} h")

    print()
    print("=" * 78)
    print("3. WHAT A PREPROCESSED-IMAGE CACHE WOULD BUY")
    print("=" * 78)

    # The deterministic stages (decode, hair removal, CLAHE, denoise,
    # resize, normalise) produce the SAME tensor every epoch, so they can
    # be computed once and cached.  Only augmentation is per-epoch.
    gpu_floor_rate = 24.0
    print(f"  GPU-only floor                      : {gpu_floor_rate:6.2f} img/s "
          f"->  epoch {N_TRAIN / gpu_floor_rate / 60:5.1f} min  ->  50 epochs "
          f"{N_TRAIN / gpu_floor_rate * 50 / 3600:5.1f} h")
    print()
    print("  If the deterministic stages were cached to disk once, every")
    print("  epoch would read a ready tensor and pay only the augmentation")
    print("  cost, moving the epoch to the GPU floor.")
    print()
    print(f"  cost of building the cache once      : "
          f"{N_TRAIN * total_ms / 1000.0 / 60:.0f} CPU-min single-core "
          f"({N_TRAIN * total_ms / 1000.0 / 6 / 60:.0f} min with 6 workers)")
    print(f"  cache size at 224x224 float16        : "
          f"{N_TRAIN * 3 * 224 * 224 * 2 / 1e9:.1f} GB")

    REPORT = {
        "decode_ms_per_image": decode_ms,
        "pipeline_ms_per_image_with_hair": total_ms,
        "pipeline_ms_per_image_without_hair": None,
        "train_pipeline_ms_per_image": train_ms,
        "loader_img_per_sec_with_hair": with_hair,
        "loader_img_per_sec_without_hair": without_hair,
        "gpu_only_floor_img_per_sec": gpu_floor_rate,
        "projected_50_epoch_hours_current": N_TRAIN / with_hair * 50 / 3600.0,
        "projected_50_epoch_hours_if_cached": N_TRAIN / gpu_floor_rate * 50 / 3600.0,
        "cache_size_gb_float16": N_TRAIN * 3 * 224 * 224 * 2 / 1e9,
        "cache_build_minutes_6_workers": N_TRAIN * total_ms / 1000.0 / 6 / 60,
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "preprocessing_attribution.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {out / 'preprocessing_attribution.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
