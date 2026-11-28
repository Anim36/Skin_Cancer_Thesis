"""Measure the peak VRAM of a REAL training step (forward + backward + optimiser).

The earlier probes used synthetic tensors.  This measures the peak on the
real train split, with the trained U-Net segmenter loaded, using the exact
authorised configuration:

  EfficientNetV2-L + pretrained, segmentation on, micro-batch 8,
  gradient accumulation 2, AMP on, CUDA.

It performs ONE optimiser step on ONE batch and then stops.  It writes
nothing and creates no checkpoint.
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
TOTAL_MIB = 8192.0


def main() -> int:
    import torch

    from utils.config import load_config

    overrides = [
        "hybrid.use_segmentation=true",
        f"hybrid.unet_checkpoint={UNET}",
        "training.batch_size=8",
        "training.gradient_accumulation_steps=2",
        "training.amp=true",
        "hardware.device=cuda",
        "hardware.num_workers=4",
    ]
    config = load_config(
        ROOT / "configs" / "default.yaml", overrides=overrides, root=ROOT
    )

    from data.pipeline import (
        build_dataloaders,
        prepare_data_from_audited_manifest,
    )

    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))
    loader, _, _ = build_dataloaders(prepared, config)

    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )

    model_config = HybridModelConfig.from_config(config, num_classes=7)
    model_config.metadata_dim = 18
    model_config.use_metadata = True
    model_config.use_segmentation = True
    model_config.unet_checkpoint = str(ROOT / UNET)

    model = HybridSkinCancerModel(model_config).to("cuda")
    model.train()

    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda")

    iterator = iter(loader)
    batch = next(iterator)

    images = batch["image"].to("cuda", non_blocking=True)
    labels = batch["label"].to("cuda", non_blocking=True)
    metadata = batch["metadata"].to("cuda", non_blocking=True)
    has_metadata = batch["has_metadata"].to("cuda", non_blocking=True)

    torch.cuda.reset_peak_memory_stats()

    start = time.time()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(images, metadata, has_metadata)
        loss = torch.nn.functional.cross_entropy(logits, labels)
    scaler.scale(loss / 2).backward()
    scaler.unscale_(optimiser)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(optimiser)
    scaler.update()
    torch.cuda.synchronize()
    elapsed_ms = (time.time() - start) * 1000.0

    allocated = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20

    print("=" * 78)
    print("REAL TRAINING-STEP PEAK VRAM (micro-batch 8, AMP, CUDA)")
    print("=" * 78)
    print(f"  peak allocated : {allocated:8.1f} MiB")
    print(f"  peak reserved  : {reserved:8.1f} MiB")
    print(f"  headroom       : {TOTAL_MIB - reserved:8.1f} MiB "
          f"of {TOTAL_MIB:.0f} MiB")
    print(f"  loss           : {float(loss):.4f}  (finite: "
          f"{bool(torch.isfinite(loss))})")
    print(f"  logits finite  : {bool(torch.isfinite(logits).all())}")
    print(f"  grad norm      : {float(grad_norm):.4f}")
    print(f"  scaler scale   : {scaler.get_scale()}")
    print(f"  step time      : {elapsed_ms:.1f} ms (fwd + bwd + opt)")
    print(f"  batch shape    : {tuple(images.shape)}")

    REPORT = {
        "peak_allocated_mib": allocated,
        "peak_reserved_mib": reserved,
        "headroom_mib": TOTAL_MIB - reserved,
        "total_vram_mib": TOTAL_MIB,
        "loss": float(loss),
        "logits_finite": bool(torch.isfinite(logits).all()),
        "grad_norm": float(grad_norm),
        "scaler_scale": scaler.get_scale(),
        "step_ms": elapsed_ms,
        "batch_shape": list(images.shape),
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_step_vram.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(f"  wrote {out / 'real_step_vram.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
