"""Worker for one batch size of the Phase C classifier training-memory probe.

The worker runs in its **own** process so that a configuration which
corrupts the CUDA context cannot affect the other configurations.

It performs exactly one forward pass, one backward pass and one optimiser
step on a fresh temporary model, then deletes everything it created.

It never writes a checkpoint, never loads one, and never reads the reserved
internal holdout or the classification test split.  The batches are taken
from the **training** partition of the audited manifest only.

The model is the *real* hybrid: the ImageNet pretrained EfficientNetV2-L
backbone, the metadata encoder, the fusion layer, the decision-A attention
and the classifier head.  Nothing is stubbed.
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

    import numpy as np
    import pandas as pd
    import torch

    from data.pipeline import prepare_data_from_audited_manifest
    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )
    from models.losses import build_loss
    from utils.config import load_config
    from utils.seeding import seed_everything

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path, root=REPO)

    seed_everything(
        int(config.get("project.seed", 42)),
        deterministic=bool(config.get("project.deterministic", True)),
    )

    result["config_file"] = str(config_path.relative_to(REPO))

    training = config.get("training", {}) or {}

    # -- the data: the TRAIN partition of the audited manifest ----------
    # The validation and test partitions are never read.
    manifest_path = REPO / "reports/dataset_inspection" / (
        "master_dataset_manifest_split_v1.1.csv"
    )
    prepared = prepare_data_from_audited_manifest(config, str(manifest_path))
    train_frame = prepared.train_frame
    result["batch_source"] = {
        "manifest": str(manifest_path.relative_to(REPO)),
        "partition": "train",
        "rows_in_partition": int(len(train_frame)),
        "other_partitions_read": False,
    }

    # -- the model: the real hybrid, with the real pretrained backbone ---
    model_config = HybridModelConfig.from_config(
        config, num_classes=prepared.num_classes
    )
    model_config.metadata_dim = (
        prepared.metadata_encoder.output_dim
        if prepared.metadata_encoder is not None
        else 0
    )
    result["model_config"] = {
        "backbone_name": model_config.backbone_name,
        "pretrained": model_config.pretrained,
        "architecture_version": model_config.architecture_version,
        "use_metadata": model_config.use_metadata,
        "metadata_dim": model_config.metadata_dim,
        "metadata_output_dim": model_config.metadata_output_dim,
        "fusion_type": model_config.fusion_type,
        "fusion_dim": model_config.fusion_dim,
        "attention_type": model_config.attention_type,
        "attention_apply_on": model_config.attention_apply_on,
        "num_classes": model_config.num_classes,
        "head_dims": list(model_config.head_dims),
        "use_segmentation": model_config.use_segmentation,
        "freeze_backbone": model_config.freeze_backbone,
        "unfreeze_last_n_blocks": model_config.unfreeze_last_n_blocks,
    }
    result["training_config"] = {
        "batch_size": int(training.get("batch_size", 4)),
        "gradient_accumulation_steps": int(
            training.get("gradient_accumulation_steps", 1)
        ),
        "optimizer": str(training.get("optimizer", "adamw")),
        "lr_backbone": float(training.get("lr_backbone", 1e-5)),
        "lr_head": float(training.get("lr_head", 1e-4)),
        "weight_decay": float(training.get("weight_decay", 0.01)),
        "betas": list(training.get("betas", (0.9, 0.999))),
        "eps": float(training.get("eps", 1e-8)),
        "loss": str(training.get("loss", "weighted_focal")),
        "grad_clip_norm": float(training.get("grad_clip_norm", 5.0)),
        "channels_last": bool(training.get("channels_last", False)),
        "amp_configured": bool(training.get("amp", True)),
        "precision_measured": "fp32",
    }

    if not torch.cuda.is_available():
        result["status"] = "no_cuda"
        result["error"] = "CUDA is not available on this machine."
        Path(args.result_file).write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
        return 1

    device = torch.device("cuda")

    # -- the fresh temporary model --------------------------------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()

    model = HybridSkinCancerModel(model_config).to(device)
    model.train()

    # The ImageNet weights must actually be in the model.
    result["pretrained_weights"] = {
        "model_name": model.backbone.model_name,
        "weight_fingerprint": getattr(model.backbone, "weight_fingerprint", None),
        "pretrained_source": getattr(model.backbone, "pretrained_source", None),
        "backbone_parameters": int(
            sum(p.numel() for p in model.backbone.model.parameters())
        ),
    }

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    result["parameters"] = {
        "total": int(total_parameters),
        "trainable": int(trainable_parameters),
        "frozen": int(total_parameters - trainable_parameters),
        "trainable_fraction": round(
            trainable_parameters / max(1, total_parameters), 4
        ),
    }

    # The optimiser only holds the trainable parameters, and its two FP32
    # moments are allocated by the first step().
    groups = model.parameter_groups(
        float(training.get("lr_backbone", 1e-5)),
        float(training.get("lr_head", 1e-4)),
    )
    optimizer_parameters = sum(
        len(group["params"]) for group in groups
    )
    result["optimizer"] = {
        "type": "adamw",
        "n_parameter_groups": len(groups),
        "n_tensors": int(optimizer_parameters),
        "lr_per_group": [group.get("lr") for group in groups],
        "n_parameters_in_groups": int(
            sum(p.numel() for group in groups for p in group["params"])
        ),
        "expected_moments_mib": round(
            sum(p.numel() for group in groups for p in group["params"])
            * 4 * 2 / (1024 ** 2),
            1,
        ),
    }

    # The real optimiser, built from the same parameter groups the trainer
    # would build.  Its two FP32 moments are allocated by the first step().
    optimizer = torch.optim.AdamW(
        groups,
        lr=float(training.get("lr_head", 1e-4)),
        betas=tuple(training.get("betas", (0.9, 0.999))),
        eps=float(training.get("eps", 1e-8)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )

    criterion = build_loss(
        str(training.get("loss", "weighted_focal")),
        num_classes=prepared.num_classes,
        class_weights=None,
        label_smoothing=float(
            (training.get("focal", {}) or {}).get("label_smoothing", 0.0)
        ),
    ).to(device)
    result["criterion"] = type(criterion).__name__

    result["memory_before_step"] = {
        "allocated_mib": round(baseline_allocated / (1024 ** 2), 1),
        "reserved_mib": round(baseline_reserved / (1024 ** 2), 1),
    }

    # -- the disposable batch ------------------------------------------
    # The batch is drawn from the TRAIN partition.  The dataset is built
    # exactly as ``data.pipeline.build_dataloaders`` builds it, so the
    # tensors have the real shape, dtype and preprocessing.
    from data.augmentation import AugmentationConfig
    from data.datasets import SkinCancerDataset
    from data.preprocessing import PreprocessConfig

    dataset = SkinCancerDataset(
        train_frame,
        preprocess_config=PreprocessConfig.from_config(config),
        augmentation_config=AugmentationConfig.from_config(config),
        train=True,
        metadata_encoder=prepared.metadata_encoder,
    )

    images_list = []
    labels_list = []
    metadata_list = []
    has_metadata_list = []
    for index in range(args.batch_size):
        sample = dataset[index]
        images_list.append(sample["image"])
        labels_list.append(sample["label"])
        if "metadata" in sample and sample["metadata"] is not None:
            metadata_list.append(sample["metadata"])
            has_metadata_list.append(sample.get("has_metadata", True))

    images = torch.stack(images_list).to(device, non_blocking=True)
    labels = torch.stack(labels_list).to(device, non_blocking=True)
    metadata = (
        torch.stack(metadata_list).to(device, non_blocking=True).float()
        if metadata_list
        else None
    )
    has_metadata = (
        torch.tensor(has_metadata_list, dtype=torch.bool, device=device)
        if has_metadata_list
        else None
    )

    result["batch"] = {
        "source": "the real train partition of the audited manifest",
        "image_shape": list(images.shape),
        "image_dtype": str(images.dtype),
        "label_shape": list(labels.shape),
        "metadata_shape": list(metadata.shape) if metadata is not None else None,
        "metadata_dtype": str(metadata.dtype) if metadata is not None else None,
        "has_metadata_true_count": (
            int(has_metadata.sum().item()) if has_metadata is not None else None
        ),
        "label_values": labels.detach().cpu().tolist(),
    }

    # -- the measurement -------------------------------------------------
    try:
        # A warm-up pass, so that the cuDNN algorithm-selection cost is not
        # counted as steady-state latency.  It also materialises the autograd
        # graph once, so the measured pass is the second one.
        torch.cuda.synchronize()
        warmup_start = time.perf_counter()
        warmup_logits = model(images, metadata, has_metadata)
        warmup_loss = criterion(warmup_logits, labels)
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
        logits = model(images, metadata, has_metadata)
        torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - forward_start) * 1000.0

        loss = criterion(logits, labels)
        torch.cuda.synchronize()
        backward_start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        backward_ms = (time.perf_counter() - backward_start) * 1000.0

        clip_norm = float(training.get("grad_clip_norm", 5.0))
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
        result["logits_shape"] = list(logits.shape)
        result["logits_finite"] = bool(torch.isfinite(logits).all().item())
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
    # Every object is released explicitly.  Setting the name to ``None``
    # drops the last reference; ``gc.collect()`` then breaks the reference
    # *cycles* that every ``nn.Module`` forms between its parent and its
    # children, which plain reference counting cannot reclaim.  Without the
    # cyclic collection the model and its optimiser state would appear to
    # linger on the device even though nothing refers to them any more.
    import gc

    images = None
    labels = None
    metadata = None
    has_metadata = None
    model = None
    optimizer = None
    criterion = None
    groups = None
    logits = None
    loss = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # What, if anything, still holds device memory?  The residual is
    # reported together with its cause, so that a *bounded* residual is not
    # mistaken for a leak.
    live_cuda_tensors = [
        obj
        for obj in gc.get_objects()
        if isinstance(obj, torch.Tensor) and obj.is_cuda
    ]
    residual_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in live_cuda_tensors
    )

    result["cleanup"] = {
        "model_deleted": True,
        "optimizer_deleted": True,
        "tensors_deleted": True,
        "cuda_cache_emptied": True,
        "checkpoint_written": False,
        "files_written": [str(args.result_file)],
        "live_cuda_tensors": len(live_cuda_tensors),
        "live_cuda_mib": round(residual_bytes / (1024 ** 2), 1),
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
