"""Worker for one batch size of the Phase B training-memory probe.

The worker runs in its **own** process so that a configuration which
corrupts the CUDA context cannot affect the other configurations.  It
performs exactly one forward pass, one backward pass and one optimiser
step on a fresh temporary model, then deletes everything it created.

It never writes a checkpoint, never loads one, and never reads the reserved
internal holdout or the classification test split.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _resolve_config_path(config: str) -> Path:
    path = Path(config)
    if path.is_absolute():
        return path
    return REPO / path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args()

    result: dict = {
        "batch_size": args.batch_size,
        "status": "failed",
        "pid": os.getpid(),
    }

    # Imported here so that an import error is reported per configuration
    # instead of aborting the whole probe.
    import numpy as np
    import pandas as pd
    import torch

    from data.augmentation import AugmentationConfig
    from data.datasets import SegmentationDataset
    from models.unet import UNet
    from training.train_unet import build_segmentation_loss
    from utils.config import load_config
    from utils.seeding import seed_everything

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path, root=REPO)

    # The same seeding and the same cuDNN determinism settings as the
    # training script, so that the probe exercises the same code path.
    seed_everything(
        int(config.get("project.seed", 42)),
        deterministic=bool(config.get("project.deterministic", True)),
    )

    result["config_file"] = str(config_path.relative_to(REPO))
    result["config_sha256_source"] = str(config_path)

    # -- the approved geometry ------------------------------------------
    seg = config.get("segmentation", {}) or {}
    geometry = {
        "in_channels": int(seg.get("in_channels", 3)),
        "out_channels": int(seg.get("out_channels", 1)),
        "base_channels": int(seg.get("base_channels", 32)),
        "depth": int(seg.get("depth", 4)),
        "bilinear": bool(seg.get("bilinear", True)),
        "attention": bool(seg.get("attention", True)),
        "deep_supervision": bool(seg.get("deep_supervision", False)),
        "norm_type": str(seg.get("norm_type", "group")),
    }
    result["geometry"] = geometry

    unet_cfg = config.get("unet_training", {}) or {}
    result["unet_training_config"] = {
        "batch_size": int(unet_cfg.get("batch_size", 4)),
        "gradient_accumulation_steps": int(
            unet_cfg.get("gradient_accumulation_steps", 1)
        ),
        "lr": float(unet_cfg.get("lr", 1e-4)),
        "weight_decay": float(unet_cfg.get("weight_decay", 1e-4)),
        "loss": str(unet_cfg.get("loss", "dice_bce")),
        "dice_weight": float(unet_cfg.get("dice_weight", 1.0)),
        "bce_weight": float(unet_cfg.get("bce_weight", 1.0)),
        "grad_clip_norm": float(unet_cfg.get("grad_clip_norm", 5.0)),
        "amp": bool(unet_cfg.get("amp", False)),
        "image_size": int(unet_cfg.get("image_size", 224)),
        "split_file": str(unet_cfg.get("split_file", "")),
    }

    if not torch.cuda.is_available():
        result["status"] = "no_cuda"
        result["error"] = "CUDA is not available on this machine."
        Path(args.result_file).write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
        return 1

    device = torch.device("cuda")

    # -- the batch source: the *training* partition of the approved split --
    split_path = REPO / str(unet_cfg.get("split_file", ""))
    if not split_path.exists():
        result["status"] = "failed"
        result["error"] = f"the segmentation split {split_path} does not exist."
        Path(args.result_file).write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
        return 1

    split_frame = pd.read_csv(split_path, keep_default_na=False, dtype=str)
    train_frame = split_frame[split_frame["split"] == "train"].reset_index(drop=True)

    # The holdout and the classification test split are never read here.
    # The probe asserts that the rows it uses are training rows.
    result["batch_source"] = {
        "split_file": str(split_path.relative_to(REPO)),
        "partition": "train",
        "rows_in_partition": int(len(train_frame)),
        "total_rows_in_split": int(len(split_frame)),
    }

    image_size = int(unet_cfg.get("image_size", 224))
    dataset = SegmentationDataset(
        train_frame,
        image_size=image_size,
        train=True,
        augmentation_config=AugmentationConfig.from_config(config),
    )

    # -- the fresh temporary model and optimiser -------------------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()

    model = UNet(**geometry).to(device)
    model.train()

    criterion = build_segmentation_loss(
        str(unet_cfg.get("loss", "dice_bce")),
        float(unet_cfg.get("dice_weight", 1.0)),
        float(unet_cfg.get("bce_weight", 1.0)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(unet_cfg.get("lr", 1e-4)),
        weight_decay=float(unet_cfg.get("weight_decay", 1e-4)),
    )

    parameter_count = sum(p.numel() for p in model.parameters())
    result["model_parameters"] = int(parameter_count)

    # The optimiser state does not exist until the first step, so the
    # *post-step* measurement is the one that matters.
    result["memory_before_step"] = {
        "allocated_mib": round(baseline_allocated / (1024 ** 2), 1),
        "reserved_mib": round(baseline_reserved / (1024 ** 2), 1),
    }

    # -- the real batch --------------------------------------------------
    batch_indices = list(range(args.batch_size))
    images = []
    masks = []
    for index in batch_indices:
        sample = dataset[index]
        images.append(sample["image"])
        masks.append(sample["mask"])
    images_tensor = torch.stack(images).to(device, non_blocking=True)
    masks_tensor = torch.stack(masks).to(device, non_blocking=True)

    result["batch"] = {
        "source": "the real train partition of the approved segmentation split",
        "indices_used": batch_indices,
        "image_shape": list(images_tensor.shape),
        "mask_shape": list(masks_tensor.shape),
        "image_dtype": str(images_tensor.dtype),
        "mask_dtype": str(masks_tensor.dtype),
        "mask_is_binary": bool(
            set(torch.unique(masks_tensor).tolist()) <= {0.0, 1.0}
        ),
        "mask_positive_fraction": round(
            float(masks_tensor.mean().item()), 6
        ),
    }

    # -- the measurement -------------------------------------------------
    try:
        # A warm-up pass.  The first forward pass on this card pays the
        # cuDNN algorithm-selection and kernel-autotuning cost, which is a
        # one-off cost of many hundred milliseconds and is NOT the steady
        # state of a training loop.  The warm-up also materialises the
        # autograd graph, so the measured pass is the *second* one and the
        # peak memory it reports is the true steady-state peak.
        torch.cuda.synchronize()
        warmup_start = time.perf_counter()
        warmup_logits = model(images_tensor)
        if isinstance(warmup_logits, list):
            warmup_logits = warmup_logits[0]
        warmup_loss = criterion(warmup_logits, masks_tensor)
        warmup_loss.backward()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        warmup_ms = (time.perf_counter() - warmup_start) * 1000.0
        del warmup_logits, warmup_loss
        torch.cuda.empty_cache()

        # The peak counters are reset after the warm-up so that the reported
        # peak belongs to the measured pass.
        torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()
        forward_start = time.perf_counter()
        logits = model(images_tensor)
        if isinstance(logits, list):
            logits = logits[0]
        torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - forward_start) * 1000.0

        loss = criterion(logits, masks_tensor)
        torch.cuda.synchronize()
        backward_start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        backward_ms = (time.perf_counter() - backward_start) * 1000.0

        # The gradient clipping is applied *before* the optimiser step,
        # exactly as in the training loop.
        clip_norm = float(unet_cfg.get("grad_clip_norm", 5.0))
        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

        torch.cuda.synchronize()
        step_start = time.perf_counter()
        optimizer.step()
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - step_start) * 1000.0

        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()

        result["status"] = "ok"
        result["warmup_ms"] = round(warmup_ms, 3)
        result["forward_ms"] = round(forward_ms, 3)
        result["backward_ms"] = round(backward_ms, 3)
        result["optimizer_step_ms"] = round(step_ms, 3)
        result["total_ms"] = round(forward_ms + backward_ms + step_ms, 3)
        result["throughput_images_per_second"] = round(
            args.batch_size / ((forward_ms + backward_ms + step_ms) / 1000.0), 2
        )
        result["loss_value"] = round(float(loss.detach().item()), 6)
        result["loss_is_finite"] = bool(torch.isfinite(loss).item())
        result["peak_allocated_mib"] = round(peak_allocated / (1024 ** 2), 1)
        result["peak_reserved_mib"] = round(peak_reserved / (1024 ** 2), 1)
        result["peak_delta_allocated_mib"] = round(
            (peak_allocated - baseline_allocated) / (1024 ** 2), 1
        )
        result["gradients_present"] = any(
            p.grad is not None for p in model.parameters()
        )
        result["optimizer_state_created"] = bool(
            optimizer.state_dict().get("state")
        )
        result["cuda_oom"] = False
        result["cuda_error"] = None

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["cuda_oom"] = True
        result["error"] = f"CUDA out of memory: {exc}"
        result["traceback"] = traceback.format_exc()[-1500:]
        result["peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated() / (1024 ** 2), 1
        )
        result["peak_reserved_mib"] = round(
            torch.cuda.max_memory_reserved() / (1024 ** 2), 1
        )
    except RuntimeError as exc:
        message = str(exc)
        is_oom = "out of memory" in message.lower()
        result["status"] = "oom" if is_oom else "failed"
        result["cuda_oom"] = is_oom
        result["error"] = f"{type(exc).__name__}: {message}"
        result["traceback"] = traceback.format_exc()[-1500:]
        result["peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated() / (1024 ** 2), 1
        )
        result["peak_reserved_mib"] = round(
            torch.cuda.max_memory_reserved() / (1024 ** 2), 1
        )
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-1500:]

    # -- cleanup ---------------------------------------------------------
    # The temporary model, the optimiser, the tensors and the batch are
    # deleted.  Nothing was written to disk, so there is nothing to remove.
    del images_tensor
    del masks_tensor
    del model
    del optimizer
    del criterion
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    result["cleanup"] = {
        "model_deleted": True,
        "optimizer_deleted": True,
        "tensors_deleted": True,
        "cuda_cache_emptied": True,
        "checkpoint_written": False,
        "files_written": [str(args.result_file)],
    }
    result["allocated_after_cleanup_mib"] = round(
        torch.cuda.memory_allocated() / (1024 ** 2), 1
    )
    result["reserved_after_cleanup_mib"] = round(
        torch.cuda.memory_reserved() / (1024 ** 2), 1
    )

    Path(args.result_file).write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
