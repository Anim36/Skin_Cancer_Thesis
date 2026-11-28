"""Size the denoise lever and prove the pipeline is cacheable.

Two questions:

  1. Is the deterministic preprocessing output IDENTICAL across calls?
     If yes, the decoded + de-haired + CLAHE + denoised + normalised tensor
     can be computed ONCE and cached, so epochs 2..50 pay only the
     per-epoch augmentation.

  2. What does the loader actually do with denoising disabled?
     This measures the ceiling of the "skip the denoiser" option (a config
     change, NOT a code change and NOT applied here).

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


def build_config(workers: int, denoise: bool):
    from utils.config import load_config

    overrides = [
        "hybrid.use_segmentation=true",
        f"hybrid.unet_checkpoint={UNET}",
        "training.batch_size=8",
        "training.gradient_accumulation_steps=2",
        "training.amp=true",
        "hardware.device=cuda",
        f"hardware.num_workers={workers}",
        f"preprocessing.denoise={str(denoise).lower()}",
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
    import numpy as np

    from utils.config import load_config
    from data.pipeline import prepare_data_from_audited_manifest

    base = build_config(6, True)
    prepared = prepare_data_from_audited_manifest(base, str(MANIFEST))

    print("=" * 78)
    print("1. IS THE DETERMINISTIC PIPELINE REPRODUCIBLE?")
    print("=" * 78)

    from data.datasets import SkinCancerDataset
    from data.preprocessing import PreprocessConfig
    from data.augmentation import AugmentationConfig

    pre_config = PreprocessConfig.from_config(base)
    dataset = SkinCancerDataset(
        prepared.train_frame.head(20),
        preprocess_config=pre_config,
        augmentation_config=AugmentationConfig.from_config(base),
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )

    identical = 0
    compared = 0
    max_delta = 0.0
    for index in range(10):
        first = dataset[index]["image"].numpy()
        second = dataset[index]["image"].numpy()
        compared += 1
        delta = float(np.abs(first - second).max())
        max_delta = max(max_delta, delta)
        if delta == 0.0:
            identical += 1

    print(f"  {identical}/{compared} samples bit-identical on a repeat call")
    print(f"  max |delta| between two calls: {max_delta:.10f}")
    print()
    if identical == compared:
        print("  -> the deterministic stages are a PURE function of the file.")
        print("     They can be computed once and cached; only the per-epoch")
        print("     augmentation is random.")
    else:
        print("  -> the deterministic stages are NOT bit-identical; a cache")
        print("     would change the numbers and must not be used.")

    print()
    print("=" * 78)
    print("2. LOADER THROUGHPUT WITH AND WITHOUT THE DENOISER (6 workers)")
    print("=" * 78)

    with_denoise = loader_rate(prepared, build_config(6, True))
    without_denoise = loader_rate(prepared, build_config(6, False))

    for label, rate in (("denoise ON  (current audited config)", with_denoise),
                        ("denoise OFF (config change, NOT applied)", without_denoise)):
        print(f"  {label:44s}: {rate:6.2f} img/s -> epoch "
              f"{N_TRAIN / rate / 60:5.1f} min -> 50 epochs "
              f"{N_TRAIN / rate * 50 / 3600:5.1f} h")

    print()
    print("  8 workers:")
    for label, denoise in (("denoise ON ", True), ("denoise OFF", False)):
        rate = loader_rate(prepared, build_config(8, denoise))
        print(f"    {label}: {rate:6.2f} img/s -> epoch "
              f"{N_TRAIN / rate / 60:5.1f} min -> 50 epochs "
              f"{N_TRAIN / rate * 50 / 3600:5.1f} h")

    REPORT = {
        "deterministic_pipeline_bit_identical": identical == compared,
        "samples_compared": compared,
        "max_delta_between_repeat_calls": max_delta,
        "loader_img_per_sec_6w_denoise_on": with_denoise,
        "loader_img_per_sec_6w_denoise_off": without_denoise,
        "projected_50_epoch_hours_6w_denoise_on": N_TRAIN / with_denoise * 50 / 3600.0,
        "projected_50_epoch_hours_6w_denoise_off": N_TRAIN / without_denoise * 50 / 3600.0,
        "observed_smoke_test_epoch_seconds": 2452.344680786133,
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "denoise_lever.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(f"  wrote {out / 'denoise_lever.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
