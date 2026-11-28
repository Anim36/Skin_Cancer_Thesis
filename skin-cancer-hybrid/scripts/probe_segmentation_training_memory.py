"""Segmentation-enabled **training** memory probe for the GTX 1070.

This is a **probe**, not training.  It exists to answer one question with
evidence: *does the complete mandated thesis architecture fit in the 8 GiB of
a GTX 1070 when it is being **trained** - i.e. with real forward *and*
backward passes through the U-Net, the lesion-focused blend, the
EfficientNetV2-L backbone, the metadata encoder, the fusion, the post-fusion
1-D attention and the seven-class head?*

What it does
============
For each requested microbatch size it runs, in its **own** subprocess:

1. builds a **fresh** hybrid model with the real ImageNet pretrained
   EfficientNetV2-L backbone, the trained U-Net segmenter loaded strictly from
   its checkpoint, the metadata encoder, the fusion layer, the decision-A 1-D
   post-fusion attention and the seven-class head;
2. feeds it **synthetic** images - no dataset file, no manifest row, no
   holdout, no test and no validation data is read;
3. runs a **warm-up** forward + backward (not measured), so the reported peak
   is the steady-state peak of a real training loop rather than the
   one-off cuDNN autotuning cost;
4. runs the **measured** iteration: forward, loss, backward, gradient
   clipping and one optimiser step, all in training mode with dropout and
   drop-path active;
5. records the peak allocated and reserved VRAM, the throughput, the forward /
   backward / step timings, the gradient presence, the NaN/Inf checks, the GPU
   temperature and any CUDA error;
6. deletes the model, the optimiser and the tensors and empties the allocator
   before the process exits.

What it never does
==================
* It never runs an epoch, a multi-epoch job or a training loop over data.
* It never writes, moves or overwrites a checkpoint.  The optimiser's state
  exists only in memory and dies with the process.
* It never reads a classification manifest, split, holdout or test set.
* It never modifies the model architecture, the class taxonomy or any
  configuration file.
* It never steps an optimiser on real data; the single step is on synthetic
  inputs and exists only to allocate the AdamW moments, which is the dominant
  *persistent* memory cost of training and must therefore be measured.

The architecture under test is the *mandated* one.  Every component is built
from the project's own configuration, and the segmenter is the checkpoint
named in the training completion report.  Nothing is substituted to make the
probe pass.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The U-Net checkpoint named in the training completion report.
DEFAULT_UNET_CHECKPOINT = (
    ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
)

#: The seven-class order the thesis mandates.
EXPECTED_CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

#: The metadata vector length, measured by fitting the project's own
#: ``MetadataEncoder`` on the **training** partition only
#: (age: 2 + sex: 5 + location_normalized: 11).
METADATA_DIM = 18

#: The recorded SHA-256 of the U-Net checkpoint, from the training completion
#: report and the U-Net validation evaluation report.
RECORDED_UNET_SHA256 = (
    "541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935"
)

#: The recorded weight fingerprint of the ImageNet EfficientNetV2-L weights.
RECORDED_BACKBONE_FINGERPRINT = "049d6eee229b4ab1"

MIB = 1024 * 1024


# ======================================================================
# GPU telemetry
# ======================================================================
def _gpu_temperature_c() -> float | None:
    """Return the GPU temperature in Celsius, or ``None`` if unavailable."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        value = pynvml.nvmlDeviceGetTemperature(
            handle, pynvml.NVML_TEMPERATURE_GPU
        )
        pynvml.nvmlShutdown()
        return float(value)
    except Exception:
        pass

    # Fall back to the driver's own query.
    try:
        import subprocess as sp

        completed = sp.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        first = completed.stdout.strip().splitlines()
        if first:
            return float(first[0].strip())
    except Exception:
        pass

    return None


def _sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ======================================================================
# The worker: one configuration, one fresh process
# ======================================================================
def run_probe(
    batch_size: int,
    precision: str,
    unet_checkpoint: Path,
    config_path: Path,
    num_classes: int,
    metadata_dim: int,
    accum_steps: int,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    """Build the full model and measure a real training step."""

    result: dict[str, Any] = {
        "batch_size": batch_size,
        "precision": precision,
        "accumulation_steps_configured": accum_steps,
        "status": "failed",
    }

    import numpy as np
    import torch

    device = torch.device("cuda")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    baseline_free, baseline_total = torch.cuda.mem_get_info()
    result["baseline_free_mib"] = baseline_free / MIB
    result["total_mib"] = baseline_total / MIB
    result["gpu_temperature_before_c"] = _gpu_temperature_c()

    try:
        from models.hybrid_model import (
            HybridModelConfig,
            HybridSkinCancerModel,
        )
        from models.losses import build_loss
        from utils.config import load_config

        config = load_config(config_path, root=ROOT)
        training = config.get("training", {}) or {}

        # -- the model, exactly as the thesis mandates ------------------
        model_config = HybridModelConfig.from_config(
            config, num_classes=num_classes
        )
        model_config.metadata_dim = metadata_dim
        model_config.use_metadata = metadata_dim > 0
        model_config.use_segmentation = True
        model_config.unet_checkpoint = str(unet_checkpoint)

        model = HybridSkinCancerModel(model_config)
        model.to(device)
        # TRAIN MODE: dropout, drop-path and batch-norm are active, exactly
        # as they are in a real training step.  The segmenter stays frozen
        # and in eval mode (the project freezes it deliberately).
        model.train()

        result["backbone_name"] = model.backbone.model_name
        result["backbone_pretrained"] = bool(model.backbone.pretrained)
        result["backbone_pretrained_source"] = model.backbone.pretrained_source
        result["backbone_weight_fingerprint"] = (
            model.backbone.weight_fingerprint
        )
        result["backbone_weight_fingerprint_matches_recorded"] = (
            model.backbone.weight_fingerprint == RECORDED_BACKBONE_FINGERPRINT
        )
        result["backbone_feature_dim"] = int(model.feature_dim)
        result["segmentation_blend"] = model.config.segmentation_blend
        result["architecture_version"] = int(model.config.architecture_version)
        result["attention_type"] = model.config.attention_type
        result["attention_apply_on"] = model.config.attention_apply_on
        result["fusion_type"] = model.config.fusion_type
        result["fusion_dim"] = int(model.config.fusion_dim)
        result["metadata_output_dim"] = int(model.metadata_feature_dim)
        result["attention_feature_dim"] = int(model.attention_feature_dim)
        result["num_classes"] = int(model.config.num_classes)
        result["total_parameters"] = int(
            sum(p.numel() for p in model.parameters())
        )
        result["segmenter_parameters"] = int(
            sum(p.numel() for p in model.segmenter.parameters())
        )
        result["segmenter_frozen"] = bool(
            all(not p.requires_grad for p in model.segmenter.parameters())
        )
        result["model_training_mode"] = bool(model.training)

        trainable = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        result["trainable_parameters"] = int(trainable)
        result["frozen_parameters"] = int(
            result["total_parameters"] - trainable
        )

        # -- the U-Net checkpoint identity ------------------------------
        result["unet_checkpoint"] = str(unet_checkpoint)
        result["unet_checkpoint_sha256"] = _sha256_of(unet_checkpoint)
        result["unet_checkpoint_sha256_matches_recorded"] = (
            result["unet_checkpoint_sha256"] == RECORDED_UNET_SHA256
        )

        # -- the loss and the optimiser ----------------------------------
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
            betas=tuple(training.get("betas", (0.9, 0.999))),
            eps=float(training.get("eps", 1e-8)),
        )
        result["optimizer"] = {
            "type": "adamw",
            "n_parameter_groups": len(groups),
            "lr_per_group": [group.get("lr") for group in groups],
            "n_parameters_in_groups": int(
                sum(p.numel() for group in groups for p in group["params"])
            ),
            "expected_moments_mib": round(
                sum(p.numel() for group in groups for p in group["params"])
                * 4 * 2 / MIB,
                1,
            ),
        }
        result["grad_clip_norm_configured"] = float(
            training.get("grad_clip_norm", 5.0)
        )

        # -- the synthetic inputs ---------------------------------------
        # Purely synthetic images: a deterministic gradient plus a
        # deterministic "lesion" disc, so the U-Net produces a non-trivial
        # mask and the blend is genuinely exercised.  No dataset file is
        # opened.
        generator = torch.Generator(device="cpu").manual_seed(
            20261113 + batch_size
        )
        images = torch.randn(
            batch_size, 3, 224, 224, generator=generator, dtype=torch.float32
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
            batch_size, metadata_dim, generator=generator, dtype=torch.float32
        ).to(device)
        has_metadata = torch.ones(batch_size, dtype=torch.bool, device=device)

        targets = torch.randint(
            0, num_classes, (batch_size,), generator=generator
        ).to(device)

        # -- the precision context --------------------------------------
        use_amp = precision == "amp"
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        def _autocast():
            if use_amp:
                return torch.autocast(device_type="cuda", dtype=amp_dtype)
            return torch.autocast(device_type="cuda", enabled=False)

        # -- the warm-up (not measured) ---------------------------------
        # The first forward/backward on this card pays the cuDNN
        # algorithm-selection cost and materialises the autograd graph.
        warmup_ms = []
        for _ in range(max(1, warmup)):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with _autocast():
                logits = model(
                    images, metadata=metadata, has_metadata=has_metadata
                )
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                result["grad_clip_norm_configured"],
            )
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            warmup_ms.append((time.perf_counter() - started) * 1000.0)
            del logits, loss

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        result["warmup_ms"] = [round(value, 3) for value in warmup_ms]

        # -- the measured iterations ------------------------------------
        forward_times: list[float] = []
        backward_times: list[float] = []
        step_times: list[float] = []
        losses: list[float] = []
        logits_samples: list[torch.Tensor] = []
        grad_norms: list[float] = []
        nan_seen = False
        inf_seen = False

        for _ in range(max(1, iterations)):
            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize()
            started = time.perf_counter()
            with _autocast():
                logits = model(
                    images, metadata=metadata, has_metadata=has_metadata
                )
                loss = criterion(logits, targets)
            torch.cuda.synchronize()
            forward_times.append((time.perf_counter() - started) * 1000.0)

            started = time.perf_counter()
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            backward_times.append((time.perf_counter() - started) * 1000.0)

            scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                result["grad_clip_norm_configured"],
            )
            grad_norms.append(float(total_norm))

            started = time.perf_counter()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            step_times.append((time.perf_counter() - started) * 1000.0)

            loss_value = float(loss.detach().item())
            losses.append(loss_value)
            if not np.isfinite(loss_value):
                if np.isnan(loss_value):
                    nan_seen = True
                else:
                    inf_seen = True

            logits_float = logits.detach().float()
            if not bool(torch.isfinite(logits_float).all().item()):
                nan_seen = nan_seen or bool(torch.isnan(logits_float).any())
                inf_seen = inf_seen or bool(torch.isinf(logits_float).any())
            logits_samples.append(logits_float.cpu())

            del logits, loss, logits_float

        stacked = torch.cat(logits_samples, dim=0)

        # -- the memory and the throughput -------------------------------
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        free_after, total_after = torch.cuda.mem_get_info()

        mean_forward = float(np.mean(forward_times))
        mean_backward = float(np.mean(backward_times))
        mean_step = float(np.mean(step_times))
        total_step_ms = mean_forward + mean_backward + mean_step

        result["status"] = "ok"
        result["forward_ms"] = round(mean_forward, 3)
        result["backward_ms"] = round(mean_backward, 3)
        result["optimizer_step_ms"] = round(mean_step, 3)
        result["total_step_ms"] = round(total_step_ms, 3)
        result["throughput_images_per_sec"] = round(
            batch_size / (total_step_ms / 1000.0), 3
        )
        result["peak_allocated_mib"] = round(peak_allocated / MIB, 1)
        result["peak_reserved_mib"] = round(peak_reserved / MIB, 1)
        result["driver_free_after_mib"] = round(free_after / MIB, 1)
        result["driver_used_mib"] = round((total_after - free_after) / MIB, 1)
        result["headroom_mib"] = round((baseline_total - peak_reserved) / MIB, 1)

        # -- the correctness checks -------------------------------------
        result["output_shape"] = list(stacked.shape)
        result["output_shape_correct"] = (
            tuple(stacked.shape) == (batch_size * iterations, num_classes)
        )
        result["logits_all_finite"] = bool(torch.isfinite(stacked).all().item())
        result["losses"] = [round(value, 6) for value in losses]
        result["loss_all_finite"] = bool(
            all(np.isfinite(value) for value in losses)
        )
        result["nan_detected"] = nan_seen
        result["inf_detected"] = inf_seen
        result["grad_norm_min"] = round(min(grad_norms), 6)
        result["grad_norm_max"] = round(max(grad_norms), 6)
        result["gradients_present"] = any(
            p.grad is not None for p in model.parameters()
        )
        result["optimizer_state_created"] = bool(
            optimizer.state_dict().get("state")
        )
        result["cuda_oom"] = False
        result["cuda_error"] = None

        # -- the gradients that actually reached the branches ------------
        result["gradient_reached"] = _gradient_reach(model)

        # -- the intermediate shapes ------------------------------------
        result["intermediates"] = _probe_intermediates(
            model, images, metadata, has_metadata, num_classes
        )

        result["gpu_temperature_after_c"] = _gpu_temperature_c()

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["cuda_oom"] = True
        result["error"] = f"CUDA out of memory: {exc}"
        result["traceback"] = traceback.format_exc()[-1500:]
        result["peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated() / MIB, 1
        )
        result["peak_reserved_mib"] = round(
            torch.cuda.max_memory_reserved() / MIB, 1
        )
        result["gpu_temperature_after_c"] = _gpu_temperature_c()
    except Exception as exc:  # noqa: BLE001 - the failure must be recorded
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-3000:]
        result["peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated() / MIB, 1
        )
        result["peak_reserved_mib"] = round(
            torch.cuda.max_memory_reserved() / MIB, 1
        )
        result["gpu_temperature_after_c"] = _gpu_temperature_c()

    return result


def _gradient_reach(model: Any) -> dict[str, Any]:
    """Report which branches received a non-zero gradient.

    This is the evidence that the backward pass actually traverses the whole
    mandated architecture rather than stopping at the fusion.
    """
    out: dict[str, Any] = {}

    def _branch(name: str, module: Any) -> None:
        if module is None:
            out[name] = {"present": False}
            return
        grads = [
            p.grad for p in module.parameters()
            if p.grad is not None and torch_finite(p.grad)
        ]
        total = float(
            sum(float(g.abs().sum()) for g in grads)
        ) if grads else 0.0
        out[name] = {
            "present": True,
            "n_grad_tensors": len(grads),
            "grad_abs_sum": round(total, 8),
            "received_gradient": total > 0.0,
        }

    def torch_finite(tensor: Any) -> bool:
        import torch

        return bool(torch.isfinite(tensor).all().item())

    _branch("backbone", model.backbone)
    _branch("metadata_encoder", model.metadata_encoder)
    _branch("fusion", model.fusion)
    _branch("attention", model.attention)
    _branch("classifier", model.classifier)
    _branch("segmenter", model.segmenter)

    return out


def _probe_intermediates(
    model: Any,
    images: Any,
    metadata: Any,
    has_metadata: Any,
    num_classes: int,
) -> dict[str, Any]:
    """Verify every intermediate tensor of the integrated training graph."""
    import torch

    out: dict[str, Any] = {}

    with torch.no_grad():
        mask = model.segment(images)
        out["mask_shape"] = list(mask.shape)
        out["mask_is_binary"] = bool(
            torch.all((mask == 0.0) | (mask == 1.0)).item()
        )
        out["mask_positive_fraction"] = round(float(mask.mean().item()), 6)

        blended = model.apply_segmentation(images, mask)
        out["blended_shape"] = list(blended.shape)
        per_image_mean = images.mean(dim=(2, 3), keepdim=True)
        out["blend_matches_lesion_focused_formula"] = bool(
            torch.allclose(
                blended,
                images * mask + per_image_mean * (1.0 - mask),
                atol=1e-5,
            )
        )

        image_features = model.extract_image_features(blended)
        out["image_feature_shape"] = list(image_features.shape)

        metadata_features = model.metadata_encoder(metadata, has_metadata)
        out["metadata_feature_shape"] = list(metadata_features.shape)

        concatenated = model.fusion.forward_concat(
            image_features, metadata_features
        )
        out["concatenated_dim"] = int(concatenated.shape[1])

        attended, weights = model.attention(concatenated, return_weights=True)
        out["attention_weight_shape"] = list(weights.shape)
        out["attention_applied_after_fusion"] = bool(
            model.attention_after_fusion
        )

        fused = model.fusion.forward_from_concatenated(attended)
        out["fused_dim"] = int(fused.shape[1])

        logits = model.classifier(fused)
        out["logits_shape"] = list(logits.shape)
        out["logits_num_classes"] = int(logits.shape[1])

    return out


# ======================================================================
# The driver
# ======================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segmentation-enabled training memory probe."
    )
    parser.add_argument(
        "--batch-sizes", default="1,2,4,8",
        help="Comma-separated microbatch sizes, probed in ascending order.",
    )
    parser.add_argument(
        "--precisions", default="fp32",
        help="Comma-separated precisions: fp32 and/or amp.",
    )
    parser.add_argument(
        "--unet-checkpoint", default=str(DEFAULT_UNET_CHECKPOINT),
        help="The trained U-Net checkpoint to attach to the hybrid model.",
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-classes", type=int, default=7)
    parser.add_argument("--metadata-dim", type=int, default=METADATA_DIM)
    parser.add_argument(
        "--accum-steps", type=int, default=4,
        help="The accumulation count the trainer would use.",
    )
    parser.add_argument(
        "--warmup", type=int, default=2,
        help="Warm-up iterations, not measured.",
    )
    parser.add_argument(
        "--iterations", type=int, default=5,
        help="Measured training steps per configuration.",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/predefence_upgrade/segmentation_training_probe",
        help="Where the per-configuration results are written.",
    )
    parser.add_argument(
        "--worker", action="store_true",
        help="Internal: run a single configuration in this process.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker:
        precision = os.environ["PROBE_PRECISION"]
        batch_size = int(os.environ["PROBE_BATCH_SIZE"])
        result = run_probe(
            batch_size=batch_size,
            precision=precision,
            unet_checkpoint=Path(os.environ["PROBE_UNET_CHECKPOINT"]),
            config_path=ROOT / args.config,
            num_classes=args.num_classes,
            metadata_dim=args.metadata_dim,
            accum_steps=args.accum_steps,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        print("PROBE_RESULT_JSON " + json.dumps(result, default=str))
        return 0 if result["status"] == "ok" else 1

    # -- the driver ------------------------------------------------------
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_sizes = [
        int(value) for value in args.batch_sizes.split(",") if value.strip()
    ]
    precisions = [
        value.strip().lower()
        for value in args.precisions.split(",") if value.strip()
    ]

    results: list[dict[str, Any]] = []

    for precision in precisions:
        for batch_size in batch_sizes:
            print(f"--- probing batch={batch_size} precision={precision} ---",
                  flush=True)

            environment = dict(os.environ)
            environment["PROBE_BATCH_SIZE"] = str(batch_size)
            environment["PROBE_PRECISION"] = precision
            environment["PROBE_UNET_CHECKPOINT"] = args.unet_checkpoint

            process = subprocess.run(
                [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker", "--config", args.config,
                    "--num-classes", str(args.num_classes),
                    "--metadata-dim", str(args.metadata_dim),
                    "--accum-steps", str(args.accum_steps),
                    "--warmup", str(args.warmup),
                    "--iterations", str(args.iterations),
                ],
                capture_output=True, text=True, env=environment,
                cwd=str(ROOT), timeout=3600,
            )

            payload: dict[str, Any] | None = None
            for line in process.stdout.splitlines():
                if line.startswith("PROBE_RESULT_JSON "):
                    payload = json.loads(line[len("PROBE_RESULT_JSON "):])

            if payload is None:
                payload = {
                    "batch_size": batch_size,
                    "precision": precision,
                    "status": "crashed",
                    "returncode": process.returncode,
                    "error": (process.stderr or "")[-3000:],
                }

            results.append(payload)
            print(
                f"    status={payload.get('status')} "
                f"peak_reserved="
                f"{payload.get('peak_reserved_mib', float('nan')):.1f} MiB "
                f"throughput="
                f"{payload.get('throughput_images_per_sec', float('nan')):.2f} "
                f"img/s",
                flush=True,
            )

            # A failure at one batch size does not stop the probe, but an
            # OOM means the next size would be worse, so the ladder stops.
            if payload.get("status") == "oom":
                print("    CUDA OOM -> stopping the batch-size ladder",
                      flush=True)
                break

    summary = {
        "generated_by": (
            "scripts/probe_segmentation_training_memory.py"
        ),
        "purpose": (
            "Training-memory (forward + backward) feasibility probe for the "
            "mandated segmentation-enabled hybrid architecture."
        ),
        "unet_checkpoint": str(args.unet_checkpoint),
        "unet_checkpoint_sha256_expected": RECORDED_UNET_SHA256,
        "backbone_weight_fingerprint_expected": (
            RECORDED_BACKBONE_FINGERPRINT
        ),
        "config": args.config,
        "num_classes": args.num_classes,
        "metadata_dim": args.metadata_dim,
        "expected_class_names": EXPECTED_CLASS_NAMES,
        "accumulation_steps_configured": args.accum_steps,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "reads_dataset": False,
        "writes_checkpoints": False,
        "results": results,
    }

    (out_dir / "segmentation_training_probe_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(
        "wrote "
        f"{out_dir / 'segmentation_training_probe_results.json'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
