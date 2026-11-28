"""Measure each preprocessing stage in isolation, at its real resolution.

The smoke test ran at ~6-10 img/s while the GPU could do 24 img/s, so the
CPU pipeline is the bottleneck.  This attributes the cost to individual
stages and, crucially, to the RESOLUTION at which each stage runs:

  * hair removal runs at the ORIGINAL image resolution (e.g. 600x450),
    because resizing first would blur the hair structures;
  * CLAHE and denoising run AFTER the resize, at 224x224.

The denoiser is ``cv2.fastNlMeansDenoisingColored``, which is
quadratically expensive in the patch search window and is known to
dominate CPU pipelines.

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
N_SAMPLES = 60


def main() -> int:
    import cv2
    import numpy as np

    from utils.config import load_config
    from data.pipeline import prepare_data_from_audited_manifest

    overrides = [
        "hybrid.use_segmentation=true",
        f"hybrid.unet_checkpoint={UNET}",
        "hardware.num_workers=4",
    ]
    config = load_config(
        ROOT / "configs" / "default.yaml", overrides=overrides, root=ROOT
    )
    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))

    from data.preprocessing import (
        PreprocessConfig,
        apply_clahe,
        denoise_image,
        normalize_image,
        remove_hair_dullrazor,
    )

    pre_config = PreprocessConfig.from_config(config)
    print("resolved preprocessing config:")
    print(f"  image_size        : {pre_config.image_size}")
    print(f"  hair_removal      : {pre_config.hair_removal} "
          f"({pre_config.hair_removal_method})")
    print(f"  clahe             : {pre_config.clahe} "
          f"(clip={pre_config.clahe_clip_limit}, grid={pre_config.clahe_grid_size})")
    print(f"  denoise           : {pre_config.denoise} "
          f"(strength={pre_config.denoise_strength})")
    print(f"  normalize         : {pre_config.normalize}")

    frame = prepared.train_frame.head(N_SAMPLES)
    paths = [str(row["image_path"]) for _, row in frame.iterrows()]

    images = []
    sizes = []
    for path in paths:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        images.append(raw)
        sizes.append((raw.shape[1], raw.shape[0]))

    from collections import Counter

    size_counter = Counter(sizes)
    print()
    print("source image resolutions (width x height):")
    for size, count in size_counter.most_common(8):
        print(f"  {size[0]}x{size[1]} : {count} images")

    def time_stage(function, items, label):
        start = time.time()
        for item in items:
            function(item)
        elapsed = (time.time() - start) * 1000.0 / len(items)
        print(f"  {label:52s} : {elapsed:8.2f} ms/image")
        return elapsed

    print()
    print("=" * 78)
    print("PER-STAGE COST (single process, real images)")
    print("=" * 78)

    decode_ms = time_stage(lambda p: cv2.imread(str(p), cv2.IMREAD_UNCHANGED),
                            paths, "1. cv2.imread (decode)")

    rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images]

    hair_ms = time_stage(lambda im: remove_hair_dullrazor(im), rgb,
                         "2. DullRazor hair removal (ORIGINAL resolution)")

    resized = [
        cv2.resize(im, (pre_config.image_size, pre_config.image_size),
                   interpolation=cv2.INTER_LINEAR)
        for im in rgb
    ]

    clahe_ms = time_stage(
        lambda im: apply_clahe(im, pre_config.clahe_clip_limit,
                               pre_config.clahe_grid_size),
        resized,
        "3. CLAHE on the L channel (224x224)",
    )

    denoise_ms = time_stage(
        lambda im: denoise_image(im, pre_config.denoise_strength),
        resized,
        "4. fastNlMeansDenoisingColored (224x224)",
    )

    norm_ms = time_stage(lambda im: normalize_image(im, pre_config.normalize),
                         resized, "5. normalise (224x224)")

    total_ms = decode_ms + hair_ms + clahe_ms + denoise_ms + norm_ms
    print(f"  {'TOTAL (deterministic pipeline)':52s} : {total_ms:8.2f} ms/image")
    print()
    print("  share of the deterministic pipeline:")
    for label, value in (
        ("decode", decode_ms),
        ("hair removal", hair_ms),
        ("CLAHE", clahe_ms),
        ("DENOISE", denoise_ms),
        ("normalise", norm_ms),
    ):
        print(f"    {label:14s} {value:8.2f} ms  ({100.0 * value / total_ms:5.1f} %)")

    print()
    print("=" * 78)
    print("PROJECTION")
    print("=" * 78)

    n_train = len(prepared.train_frame)
    for workers in (4, 6, 8):
        ideal = n_train * total_ms / 1000.0 / workers
        print(f"  {workers} workers: pipeline floor {ideal / 60:6.1f} min/epoch "
              f"-> 50 epochs {ideal * 50 / 3600:6.1f} h")
    print(f"  GPU floor (24.0 img/s)          : "
          f"{n_train / 24.0 / 60:6.1f} min/epoch -> 50 epochs "
          f"{n_train / 24.0 * 50 / 3600:6.1f} h")

    print()
    print("  If the deterministic stages were cached once (they are identical")
    print("  every epoch), the epoch cost would fall to the GPU floor plus the")
    print("  per-epoch augmentation only.")

    REPORT = {
        "n_samples_measured": len(images),
        "source_resolutions": {f"{w}x{h}": c
                               for (w, h), c in size_counter.most_common()},
        "stage_ms_per_image": {
            "decode": decode_ms,
            "hair_removal_dullrazor_original_resolution": hair_ms,
            "clahe_224": clahe_ms,
            "denoise_fastnlmeans_224": denoise_ms,
            "normalise_224": norm_ms,
            "total_deterministic": total_ms,
        },
        "share_percent": {
            "decode": 100.0 * decode_ms / total_ms,
            "hair_removal": 100.0 * hair_ms / total_ms,
            "clahe": 100.0 * clahe_ms / total_ms,
            "denoise": 100.0 * denoise_ms / total_ms,
            "normalise": 100.0 * norm_ms / total_ms,
        },
        "projection_50_epoch_hours_by_workers": {
            str(w): n_train * total_ms / 1000.0 / w * 50 / 3600.0
            for w in (4, 6, 8)
        },
        "gpu_floor_50_epoch_hours": n_train / 24.0 * 50 / 3600.0,
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage_attribution.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {out / 'stage_attribution.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
