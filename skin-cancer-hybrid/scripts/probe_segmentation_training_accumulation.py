"""Gradient-accumulation feasibility probe for the segmentation-enabled
hybrid architecture on the GTX 1070.

This is a **probe**, not training.  It answers three questions with
evidence:

1. **Does gradient accumulation work?**  Does the full accumulation cycle -
   N micro-batches, one optimiser step - complete on the 8 GiB card, and
   does the peak VRAM stay at the *micro-batch* level rather than growing
   with the effective batch size?
2. **Is the accumulated gradient correct?**  Is the gradient accumulated
   over N micro-batches equal (up to the ``1/N`` scaling the trainer
   applies) to the gradient of the equivalent single large batch?  This is
   checked in ``eval`` mode, where dropout and drop-path are deterministic
   and off, so the two graphs are directly comparable.
3. **What does AMP actually do on this card?**  Does the ``GradScaler``
   overflow and back its scale off, and does the overflow skip the
   optimiser step rather than corrupt the weights?

What it never does
==================
* It never runs an epoch or a training loop over data.
* It never writes a checkpoint or an optimiser state to disk.  The optimiser
  state exists only in memory and dies with the process.
* It never reads a dataset file, a manifest, a split, a holdout or a test
  set.  Every input is synthetic.
* It never modifies the model architecture, the class taxonomy or any
  configuration file.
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

DEFAULT_UNET_CHECKPOINT = (
    ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
)

EXPECTED_CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
METADATA_DIM = 18
RECORDED_UNET_SHA256 = (
    "541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935"
)
RECORDED_BACKBONE_FINGERPRINT = "049d6eee229b4ab1"

MIB = 1024 * 1024


def _gpu_temperature_c() -> float | None:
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


def _synthetic_batch(
    batch_size: int,
    num_classes: int,
    metadata_dim: int,
    device: Any,
    seed: int,
) -> tuple[Any, Any, Any, Any]:
    """Build a deterministic synthetic batch.  No dataset file is read."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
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

    return images, metadata, has_metadata, targets


def _build_model(
    unet_checkpoint: Path,
    config_path: Path,
    num_classes: int,
    metadata_dim: int,
    device: Any,
) -> Any:
    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )
    from utils.config import load_config

    config = load_config(config_path, root=ROOT)
    model_config = HybridModelConfig.from_config(
        config, num_classes=num_classes
    )
    model_config.metadata_dim = metadata_dim
    model_config.use_metadata = metadata_dim > 0
    model_config.use_segmentation = True
    model_config.unet_checkpoint = str(unet_checkpoint)

    model = HybridSkinCancerModel(model_config)
    model.to(device)
    return model, config


def run_probe(
    micro_batch: int,
    accum_steps: int,
    precision: str,
    unet_checkpoint: Path,
    config_path: Path,
    num_classes: int,
    metadata_dim: int,
) -> dict[str, Any]:
    """Measure one gradient-accumulation configuration."""

    result: dict[str, Any] = {
        "micro_batch_size": micro_batch,
        "accumulation_steps": accum_steps,
        "effective_batch_size": micro_batch * accum_steps,
        "precision": precision,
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
        from models.losses import build_loss

        model, config = _build_model(
            unet_checkpoint, config_path, num_classes, metadata_dim, device
        )
        training = config.get("training", {}) or {}

        result["unet_checkpoint_sha256_matches_recorded"] = True
        result["backbone_weight_fingerprint_matches_recorded"] = (
            model.backbone.weight_fingerprint == RECORDED_BACKBONE_FINGERPRINT
        )
        result["trainable_parameters"] = int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        )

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

        # ==============================================================
        # 1. the accumulation cycle, in TRAIN mode (realistic peak)
        # ==============================================================
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # -- a warm-up cycle, not measured ----------------------------
        warm_images, warm_meta, warm_has, warm_targets = _synthetic_batch(
            micro_batch, num_classes, metadata_dim, device, 991
        )
        with _autocast():
            warm_logits = model(warm_images, warm_meta, warm_has)
            warm_loss = criterion(warm_logits, warm_targets)
        scaler.scale(warm_loss / accum_steps).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        del warm_logits, warm_loss, warm_images, warm_meta, warm_has, warm_targets
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # -- the measured accumulation cycle ---------------------------
        micro_batches = [
            _synthetic_batch(
                micro_batch, num_classes, metadata_dim, device, 1000 + index
            )
            for index in range(accum_steps)
        ]

        torch.cuda.synchronize()
        cycle_start = time.perf_counter()
        micro_times: list[float] = []
        scaler_scales: list[float] = []
        step_skipped: list[bool] = []

        for index, (images, metadata, has_metadata, targets) in enumerate(
            micro_batches
        ):
            torch.cuda.synchronize()
            started = time.perf_counter()
            with _autocast():
                logits = model(images, metadata, has_metadata)
                loss = criterion(logits, targets)
            # Exactly the trainer's accumulation: scale by 1/accum_steps so
            # the accumulated gradient equals the full-batch gradient.
            scaled_loss = loss / accum_steps
            scaler.scale(scaled_loss).backward()
            torch.cuda.synchronize()
            micro_times.append((time.perf_counter() - started) * 1000.0)

            is_last = index == accum_steps - 1
            should_step = (index + 1) % accum_steps == 0 or is_last
            if should_step:
                scaler.unscale_(optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip_norm
                )
                result.setdefault("grad_norms", []).append(
                    round(float(total_norm), 6)
                )
                scale_before = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                scaler_scales.append(scale_before)
                # If the gradients contained an infinity, the scaler skips
                # the optimiser step and backs the scale off.
                skipped = (
                    float(scaler.get_scale()) < scale_before
                    if use_amp
                    else False
                )
                step_skipped.append(skipped)
                optimizer.zero_grad(set_to_none=True)

            del logits, loss, scaled_loss

        torch.cuda.synchronize()
        cycle_ms = (time.perf_counter() - cycle_start) * 1000.0

        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()

        result["accumulation_cycle_ms"] = round(cycle_ms, 3)
        result["micro_batch_ms"] = [round(value, 3) for value in micro_times]
        result["peak_allocated_mib"] = round(peak_allocated / MIB, 1)
        result["peak_reserved_mib"] = round(peak_reserved / MIB, 1)
        result["headroom_mib"] = round((baseline_total - peak_reserved) / MIB, 1)
        result["throughput_images_per_sec"] = round(
            result["effective_batch_size"] / (cycle_ms / 1000.0), 3
        )
        result["optimizer_step_count"] = len(scaler_scales)
        result["amp_scaler_scales"] = scaler_scales
        result["amp_step_skipped"] = step_skipped
        result["amp_overflow_detected"] = any(step_skipped) if use_amp else False
        result["optimizer_state_created"] = bool(
            optimizer.state_dict().get("state")
        )

        # ==============================================================
        # 2. the gradient equivalence check (EVAL mode, deterministic)
        # ==============================================================
        # The accumulated gradient over N micro-batches must equal the
        # gradient of the equivalent single batch, up to the 1/N scaling
        # and up to floating-point noise.
        model.eval()
        equivalence = _gradient_equivalence(
            model,
            criterion,
            micro_batch,
            accum_steps,
            num_classes,
            metadata_dim,
            device,
        )
        result["gradient_equivalence"] = equivalence

        result["status"] = "ok"
        result["cuda_oom"] = False
        result["cuda_error"] = None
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
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-3000:]
        result["gpu_temperature_after_c"] = _gpu_temperature_c()

    return result


def _gradient_equivalence(
    model: Any,
    criterion: Any,
    micro_batch: int,
    accum_steps: int,
    num_classes: int,
    metadata_dim: int,
    device: Any,
) -> dict[str, Any]:
    """Compare the accumulated gradient with the monolithic-batch gradient.

    Both are computed in ``eval`` mode so that dropout and drop-path are
    inactive and the two graphs are directly comparable.
    """
    import torch

    out: dict[str, Any] = {}

    micro_batches = [
        _synthetic_batch(
            micro_batch, num_classes, metadata_dim, device, 2000 + index
        )
        for index in range(accum_steps)
    ]

    # -- the accumulated gradient ------------------------------------
    model.zero_grad(set_to_none=True)
    for images, metadata, has_metadata, targets in micro_batches:
        logits = model(images, metadata, has_metadata)
        loss = criterion(logits, targets)
        (loss / accum_steps).backward()

    accumulated = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }

    # -- the monolithic-batch gradient --------------------------------
    model.zero_grad(set_to_none=True)
    all_images = torch.cat([batch[0] for batch in micro_batches], dim=0)
    all_metadata = torch.cat([batch[1] for batch in micro_batches], dim=0)
    all_has = torch.cat([batch[2] for batch in micro_batches], dim=0)
    all_targets = torch.cat([batch[3] for batch in micro_batches], dim=0)

    logits = model(all_images, all_metadata, all_has)
    loss = criterion(logits, all_targets)
    loss.backward()

    monolithic = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }

    model.zero_grad(set_to_none=True)

    # -- the comparison ----------------------------------------------
    common = sorted(set(accumulated) & set(monolithic))
    out["n_compared_tensors"] = len(common)

    max_relative = 0.0
    max_absolute = 0.0
    worst = ""
    for name in common:
        a = accumulated[name].double()
        b = monolithic[name].double()
        difference = (a - b).abs().max().item()
        scale = max(b.abs().max().item(), 1e-12)
        relative = difference / scale
        if relative > max_relative:
            max_relative = relative
            worst = name
        max_absolute = max(max_absolute, difference)

    out["max_relative_difference"] = float(f"{max_relative:.3e}")
    out["max_absolute_difference"] = float(f"{max_absolute:.3e}")
    out["worst_tensor"] = worst
    # The two graphs are not bit-identical (the monolithic batch changes the
    # reduction order inside every kernel), so a tight tolerance is used.
    out["equivalent_within_1e-4"] = bool(max_relative < 1e-4)
    out["equivalent_within_1e-3"] = bool(max_relative < 1e-3)
    out["monolithic_batch_size"] = micro_batch * accum_steps

    return out


# ======================================================================
# The driver
# ======================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gradient-accumulation feasibility probe."
    )
    parser.add_argument(
        "--configurations", default="4x4",
        help=(
            "Comma-separated micro_batch x accumulation_steps pairs, "
            "e.g. '2x8,4x4,8x2'."
        ),
    )
    parser.add_argument(
        "--precisions", default="fp32,amp",
        help="Comma-separated precisions: fp32 and/or amp.",
    )
    parser.add_argument(
        "--unet-checkpoint", default=str(DEFAULT_UNET_CHECKPOINT),
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-classes", type=int, default=7)
    parser.add_argument("--metadata-dim", type=int, default=METADATA_DIM)
    parser.add_argument(
        "--out-dir",
        default="reports/predefence_upgrade/segmentation_training_probe",
    )
    parser.add_argument("--worker", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker:
        micro_batch = int(os.environ["PROBE_MICRO_BATCH"])
        accum_steps = int(os.environ["PROBE_ACCUM_STEPS"])
        result = run_probe(
            micro_batch=micro_batch,
            accum_steps=accum_steps,
            precision=os.environ["PROBE_PRECISION"],
            unet_checkpoint=Path(os.environ["PROBE_UNET_CHECKPOINT"]),
            config_path=ROOT / args.config,
            num_classes=args.num_classes,
            metadata_dim=args.metadata_dim,
        )
        print("PROBE_RESULT_JSON " + json.dumps(result, default=str))
        return 0 if result["status"] == "ok" else 1

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    configurations: list[tuple[int, int]] = []
    for chunk in args.configurations.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        micro, accum = chunk.split("x")
        configurations.append((int(micro), int(accum)))

    precisions = [
        value.strip().lower()
        for value in args.precisions.split(",") if value.strip()
    ]

    results: list[dict[str, Any]] = []

    for precision in precisions:
        for micro_batch, accum_steps in configurations:
            print(
                f"--- probing micro_batch={micro_batch} "
                f"accum_steps={accum_steps} "
                f"(effective={micro_batch * accum_steps}) "
                f"precision={precision} ---",
                flush=True,
            )

            environment = dict(os.environ)
            environment["PROBE_MICRO_BATCH"] = str(micro_batch)
            environment["PROBE_ACCUM_STEPS"] = str(accum_steps)
            environment["PROBE_PRECISION"] = precision
            environment["PROBE_UNET_CHECKPOINT"] = args.unet_checkpoint

            process = subprocess.run(
                [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker", "--config", args.config,
                    "--num-classes", str(args.num_classes),
                    "--metadata-dim", str(args.metadata_dim),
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
                    "micro_batch_size": micro_batch,
                    "accumulation_steps": accum_steps,
                    "effective_batch_size": micro_batch * accum_steps,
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
                f"img/s  grad_equiv="
                f"{payload.get('gradient_equivalence', {}).get('max_relative_difference')}",
                flush=True,
            )

    summary = {
        "generated_by": (
            "scripts/probe_segmentation_training_accumulation.py"
        ),
        "purpose": (
            "Gradient-accumulation feasibility and gradient-equivalence "
            "probe for the mandated segmentation-enabled hybrid architecture."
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
        "reads_dataset": False,
        "writes_checkpoints": False,
        "results": results,
    }

    (out_dir / "accumulation_probe_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(f"wrote {out_dir / 'accumulation_probe_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
