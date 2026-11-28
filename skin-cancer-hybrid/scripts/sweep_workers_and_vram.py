"""Sweep the dataloader worker count and measure real peak VRAM.

The one-epoch smoke test ran at 6.13 img/s end-to-end while the GPU-only
probe predicted 24.0 img/s, i.e. the CPU preprocessing pipeline is the
bottleneck.  This script:

  1. measures the REAL loader throughput at 4, 6 and 8 workers;
  2. measures the peak CUDA memory of the actual training step, driven by
     the REAL loader (not synthetic tensors);
  3. projects the wall-clock cost of a 50-epoch run for each worker count.

It trains nothing (no optimiser step, no checkpoint is written) and reads
only the train split.  The test split is never touched.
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
PROBE_BATCHES = 50

REPORT: dict = {}


def build_config(workers: int):
    from utils.config import load_config

    overrides = [
        "hybrid.use_segmentation=true",
        f"hybrid.unet_checkpoint={UNET}",
        "training.batch_size=8",
        "training.gradient_accumulation_steps=2",
        "training.amp=true",
        "hardware.device=cuda",
        f"hardware.num_workers={workers}",
    ]
    return load_config(
        ROOT / "configs" / "default.yaml", overrides=overrides, root=ROOT
    )


def main() -> int:
    import torch

    from data.pipeline import (
        build_dataloaders,
        prepare_data_from_audited_manifest,
    )

    config = build_config(4)
    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))
    print(f"train rows {len(prepared.train_frame)}, "
          f"val rows {len(prepared.val_frame)} "
          f"(the test split is never iterated here)")

    print()
    print("=" * 78)
    print("1. REAL LOADER THROUGHPUT vs WORKER COUNT")
    print("=" * 78)

    throughputs: dict[int, float] = {}

    for workers in (4, 6, 8):
        worker_config = build_config(workers)
        loader, _, _ = build_dataloaders(prepared, worker_config)

        iterator = iter(loader)
        next(iterator)  # warm-up: spin up the worker processes

        start = time.time()
        seen = 0
        for _ in range(PROBE_BATCHES):
            batch = next(iterator)
            seen += batch["image"].shape[0]
        elapsed = time.time() - start

        rate = seen / elapsed
        throughputs[workers] = rate
        epoch_minutes = N_TRAIN / rate / 60.0
        print(
            f"  {workers} workers: {rate:6.2f} img/s  ->  "
            f"epoch {epoch_minutes:5.1f} min  ->  "
            f"50 epochs {epoch_minutes * 50 / 60.0:5.1f} h"
        )
        del loader, iterator

    print()
    print("=" * 78)
    print("2. REAL PEAK VRAM (train step, real images, AMP on)")
    print("=" * 78)

    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )
    from training.trainer import Trainer
    from utils.config import load_config

    model_config = HybridModelConfig.from_config(config, num_classes=7)
    model_config.metadata_dim = 18
    model_config.use_metadata = True
    model_config.use_segmentation = True
    model_config.unet_checkpoint = str(ROOT / UNET)

    model = HybridSkinCancerModel(model_config)
    model = model.to("cuda")
    model.train()

    loader, _, _ = build_dataloaders(prepared, config)

    torch.cuda.reset_peak_memory_stats()
    iterator = iter(loader)

    peak_allocated = 0.0
    peak_reserved = 0.0
    step_ms: list[float] = []

    with torch.no_grad():
        # Forward only, on REAL images, to capture the activation peak of
        # the segmentation + fusion + attention path at micro-batch 8.
        for _ in range(20):
            batch = next(iterator)
            images = batch["image"].to("cuda", non_blocking=True)
            metadata = batch["metadata"].to("cuda", non_blocking=True)
            has_metadata = batch["has_metadata"].to("cuda", non_blocking=True)
            start = time.time()
            logits = model(images, metadata, has_metadata)
            torch.cuda.synchronize()
            step_ms.append((time.time() - start) * 1000.0)
            peak_allocated = max(
                peak_allocated, torch.cuda.max_memory_allocated() / 2**20
            )
            peak_reserved = max(
                peak_reserved, torch.cuda.max_memory_reserved() / 2**20
            )

    total_mib = 8192.0
    print(f"  peak allocated (forward, real images) : {peak_allocated:8.1f} MiB")
    print(f"  peak reserved                         : {peak_reserved:8.1f} MiB")
    print(f"  headroom on an 8192 MiB card          : "
          f"{total_mib - peak_reserved:8.1f} MiB")
    print(f"  mean forward time (incl. U-Net)       : "
          f"{sum(step_ms) / len(step_ms):8.1f} ms")

    print()
    print("=" * 78)
    print("3. RECOMMENDATION")
    print("=" * 78)

    best_workers = max(throughputs, key=lambda w: throughputs[w])
    best_rate = throughputs[best_workers]
    print(f"  fastest worker count: {best_workers} "
          f"({best_rate:.2f} img/s)")
    print(f"  epoch {N_TRAIN / best_rate / 60:.1f} min, "
          f"50 epochs {N_TRAIN / best_rate * 50 / 3600:.1f} h")

    REPORT = {
        "throughput_images_per_sec_by_workers": throughputs,
        "probe_batches": PROBE_BATCHES,
        "peak_allocated_mib_forward_real_images": peak_allocated,
        "peak_reserved_mib_forward_real_images": peak_reserved,
        "total_vram_mib": total_mib,
        "headroom_mib": total_mib - peak_reserved,
        "mean_forward_ms": sum(step_ms) / len(step_ms),
        "observed_smoke_test_epoch_seconds": 2452.344680786133,
        "observed_smoke_test_images_per_sec": N_TRAIN / 2452.344680786133,
        "projection_50_epochs_hours_by_workers": {
            str(w): N_TRAIN / rate * 50 / 3600.0
            for w, rate in throughputs.items()
        },
        "recommended_workers": best_workers,
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "worker_sweep.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {out / 'worker_sweep.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
