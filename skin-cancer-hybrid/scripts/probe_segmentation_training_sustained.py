"""Sustained stability probe: does AMP settle on the GTX 1070, and is it
actually faster than FP32 over a realistic training run?

This is a **probe**, not training.  It runs a bounded number of synthetic
training steps (default 40) on synthetic data only, in a throw-away process,
and records:

* how many optimiser steps the ``GradScaler`` **skipped** because the
  gradients overflowed, and how the scale factor converges;
* whether the loss stays finite throughout;
* the steady-state throughput, measured only after the scaler has settled;
* the FP32 counterpart of the same run, for a like-for-like comparison.

It never writes a checkpoint and never reads a dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_UNET_CHECKPOINT = (
    ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
)
MIB = 1024 * 1024


def run(
    precision: str,
    micro_batch: int,
    steps: int,
    unet_checkpoint: Path,
    config_path: Path,
    num_classes: int = 7,
    metadata_dim: int = 18,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "precision": precision,
        "micro_batch_size": micro_batch,
        "requested_steps": steps,
        "status": "failed",
    }

    import numpy as np
    import torch

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        from models.hybrid_model import (
            HybridModelConfig,
            HybridSkinCancerModel,
        )
        from models.losses import build_loss
        from utils.config import load_config

        config = load_config(config_path, root=ROOT)
        training = config.get("training", {}) or {}

        model_config = HybridModelConfig.from_config(
            config, num_classes=num_classes
        )
        model_config.metadata_dim = metadata_dim
        model_config.use_metadata = True
        model_config.use_segmentation = True
        model_config.unet_checkpoint = str(unet_checkpoint)

        model = HybridSkinCancerModel(model_config)
        model.to(device)
        model.train()

        criterion = build_loss(
            str(training.get("loss", "weighted_focal")),
            num_classes=num_classes,
            class_weights=None,
            gamma=float((training.get("focal", {}) or {}).get("gamma", 2.0)),
        ).to(device)

        groups = model.parameter_groups(
            float(training.get("lr_backbone", 1e-5)),
            float(training.get("lr_head", 1e-4)),
        )
        optimizer = torch.optim.AdamW(
            groups,
            lr=float(training.get("lr_head", 1e-4)),
            weight_decay=float(training.get("weight_decay", 0.01)),
        )
        clip_norm = float(training.get("grad_clip_norm", 5.0))

        use_amp = precision == "amp"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        def _autocast():
            if use_amp:
                return torch.autocast(device_type="cuda", dtype=torch.float16)
            return torch.autocast(device_type="cuda", enabled=False)

        generator = torch.Generator(device="cpu").manual_seed(4242)
        images = torch.randn(
            micro_batch, 3, 224, 224, generator=generator, dtype=torch.float32
        )
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 224),
            torch.linspace(-1, 1, 224),
            indexing="ij",
        )
        disc = ((xx - 0.15) ** 2 + (yy + 0.1) ** 2) < 0.25**2
        images[:, :, disc] += 2.5
        images = images.to(device)

        metadata = torch.randn(
            micro_batch, metadata_dim, generator=generator, dtype=torch.float32
        ).to(device)
        has_metadata = torch.ones(micro_batch, dtype=torch.bool, device=device)
        targets = torch.randint(
            0, num_classes, (micro_batch,), generator=generator
        ).to(device)

        skipped_steps = 0
        scale_trace: list[float] = []
        losses: list[float] = []
        durations: list[float] = []
        nan_loss = False
        inf_loss = False

        # -- the warm-up steps (not measured) ---------------------------
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                logits = model(images, metadata, has_metadata)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            before = float(scaler.get_scale()) if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            if use_amp and float(scaler.get_scale()) < before:
                skipped_steps += 1
            del logits, loss

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # -- the measured steps ----------------------------------------
        for step in range(steps):
            torch.cuda.synchronize()
            started = time.perf_counter()

            with _autocast():
                logits = model(images, metadata, has_metadata)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            before = float(scaler.get_scale()) if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            after = float(scaler.get_scale()) if use_amp else 1.0
            torch.cuda.synchronize()

            durations.append((time.perf_counter() - started) * 1000.0)
            if use_amp:
                scale_trace.append(after)
                if after < before:
                    skipped_steps += 1

            value = float(loss.detach().item())
            losses.append(value)
            if np.isnan(value):
                nan_loss = True
            elif np.isinf(value):
                inf_loss = True

            del logits, loss

        # -- the steady-state throughput (after the scaler settled) -----
        steady = durations[max(5, len(durations) // 2):]
        mean_ms = float(np.mean(steady))

        result["status"] = "ok"
        result["measured_steps"] = steps
        result["skipped_steps"] = skipped_steps
        result["skipped_fraction"] = round(skipped_steps / max(1, steps), 4)
        result["final_scaler_scale"] = (
            scale_trace[-1] if scale_trace else None
        )
        result["initial_scaler_scale"] = (
            scale_trace[0] if scale_trace else None
        )
        result["scaler_scale_trace_head"] = scale_trace[:12]
        result["scaler_scale_trace_tail"] = scale_trace[-5:]
        result["loss_first"] = round(losses[0], 6)
        result["loss_last"] = round(losses[-1], 6)
        result["loss_mean_first_half"] = round(
            float(np.mean(losses[: len(losses) // 2])), 6
        )
        result["loss_mean_second_half"] = round(
            float(np.mean(losses[len(losses) // 2:])), 6
        )
        result["loss_all_finite"] = bool(
            all(np.isfinite(value) for value in losses)
        )
        result["nan_loss_detected"] = nan_loss
        result["inf_loss_detected"] = inf_loss
        result["mean_step_ms"] = round(mean_ms, 3)
        result["throughput_images_per_sec"] = round(
            micro_batch / (mean_ms / 1000.0), 3
        )
        result["peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated() / MIB, 1
        )
        result["peak_reserved_mib"] = round(
            torch.cuda.max_memory_reserved() / MIB, 1
        )
        result["cuda_oom"] = False
        result["cuda_error"] = None

    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-2500:]

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sustained AMP vs FP32 stability probe."
    )
    parser.add_argument("--precisions", default="fp32,amp")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--unet-checkpoint", default=str(DEFAULT_UNET_CHECKPOINT)
    )
    parser.add_argument(
        "--out",
        default=(
            "reports/predefence_upgrade/segmentation_training_probe/"
            "sustained_stability_results.json"
        ),
    )
    args = parser.parse_args()

    results = []
    for precision in [
        value.strip().lower()
        for value in args.precisions.split(",")
        if value.strip()
    ]:
        print(f"--- sustained probe: {precision} micro_batch={args.micro_batch} ---",
              flush=True)
        outcome = run(
            precision=precision,
            micro_batch=args.micro_batch,
            steps=args.steps,
            unet_checkpoint=Path(args.unet_checkpoint),
            config_path=ROOT / args.config,
        )
        results.append(outcome)
        print(
            f"    status={outcome['status']} "
            f"skipped={outcome.get('skipped_steps')} "
            f"final_scale={outcome.get('final_scaler_scale')} "
            f"throughput={outcome.get('throughput_images_per_sec')} img/s "
            f"peak_reserved={outcome.get('peak_reserved_mib')} MiB",
            flush=True,
        )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "generated_by": (
                    "scripts/probe_segmentation_training_sustained.py"
                ),
                "purpose": (
                    "Sustained AMP vs FP32 stability probe on synthetic data."
                ),
                "reads_dataset": False,
                "writes_checkpoints": False,
                "results": results,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print()
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
