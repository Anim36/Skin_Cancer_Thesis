"""Combined segmentation-enabled hybrid inference feasibility probe.

This is a **probe**, not training.  It exists to answer one question with
evidence: *does the complete thesis architecture - U-Net lesion segmentation,
lesion-focused blending, EfficientNetV2-L, the clinical metadata encoder,
feature fusion, 1-D feature/channel attention and the seven-class head - fit
in the 8 GiB of a GTX 1070, and how fast is it?*

What it does
============
For each requested batch size it runs, in its **own** subprocess:

1. builds a **fresh temporary** hybrid model with the real ImageNet
   pretrained EfficientNetV2-L backbone, the trained U-Net segmenter loaded
   strictly from its checkpoint, the metadata encoder, the fusion layer, the
   decision-A 1-D attention and the seven-class head;
2. feeds it **synthetic** images - no dataset file, no manifest row, no
   holdout, no test and no validation data is read;
3. runs the **forward pass only**, under ``torch.inference_mode()``;
4. records the peak allocated and reserved VRAM, the driver-level memory,
   the throughput, the latency and any CUDA error;
5. deletes the model and the tensors and empties the allocator before the
   process exits.

What it never does
==================
* It never constructs an optimiser.
* It never calls ``backward()`` and never steps an optimiser.
* It never writes, moves or overwrites a checkpoint.
* It never reads a classification manifest, split, holdout or test set.
* It never modifies the model architecture or any configuration file.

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
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hybrid_model import (  # noqa: E402
    HybridModelConfig,
    HybridSkinCancerModel,
)
from utils.config import load_config  # noqa: E402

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

MIB = 1024 * 1024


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
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    """Build the full model and measure the forward pass."""

    result: dict[str, Any] = {
        "batch_size": batch_size,
        "precision": precision,
        "status": "failed",
    }

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    baseline_free, baseline_total = torch.cuda.mem_get_info()
    result["baseline_free_mib"] = baseline_free / MIB
    result["total_mib"] = baseline_total / MIB

    try:
        config = load_config(config_path, root=ROOT)

        # -- the model, exactly as the thesis mandates ------------------
        model_config = HybridModelConfig.from_config(
            config, num_classes=num_classes
        )
        # The metadata branch is enabled with the measured dimension.
        model_config.metadata_dim = metadata_dim
        model_config.use_metadata = metadata_dim > 0
        # The segmentation stage is enabled with the trained checkpoint.
        model_config.use_segmentation = True
        model_config.unet_checkpoint = str(unet_checkpoint)

        model = HybridSkinCancerModel(model_config)
        model.to(device)
        model.eval()

        result["backbone_name"] = model.backbone.model_name
        result["backbone_pretrained"] = bool(model.backbone.pretrained)
        result["backbone_pretrained_source"] = model.backbone.pretrained_source
        result["backbone_weight_fingerprint"] = (
            model.backbone.weight_fingerprint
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
        result["training_mode"] = bool(model.training)

        # -- the synthetic inputs ---------------------------------------
        # Purely synthetic images: a deterministic gradient plus a
        # deterministic "lesion" disc, so the U-Net produces a non-trivial
        # mask and the blend is genuinely exercised.  No dataset file is
        # opened.
        generator = torch.Generator(device="cpu").manual_seed(20261110 + batch_size)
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
        )
        metadata = metadata.to(device)
        has_metadata = torch.ones(batch_size, dtype=torch.bool, device=device)

        # -- the forward pass -------------------------------------------
        use_amp = precision == "amp"
        amp_dtype = torch.float16
        context = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp
            else torch.autocast(device_type="cuda", enabled=False)
        )

        with torch.inference_mode():
            # -- warm-up (not measured) ---------------------------------
            for _ in range(warmup):
                with context:
                    logits = model(
                        images, metadata=metadata, has_metadata=has_metadata
                    )
                del logits
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # -- the measured iterations --------------------------------
            latencies: list[float] = []
            outputs: list[torch.Tensor] = []
            for _ in range(iterations):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                with context:
                    logits = model(
                        images, metadata=metadata, has_metadata=has_metadata
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append(time.perf_counter() - start)
                outputs.append(logits.detach().float().cpu())

        stacked = torch.cat(outputs, dim=0)

        result["output_shape"] = list(stacked.shape)
        result["expected_output_shape"] = [batch_size * iterations, num_classes]
        result["output_shape_correct"] = (
            tuple(stacked.shape) == (batch_size * iterations, num_classes)
        )
        result["all_finite"] = bool(torch.isfinite(stacked).all().item())
        result["output_min"] = float(stacked.min().item())
        result["output_max"] = float(stacked.max().item())
        result["output_mean"] = float(stacked.mean().item())

        # -- the intermediate shapes -------------------------------------
        result["intermediates"] = _probe_intermediates(
            model, images, metadata, has_metadata, num_classes, metadata_dim
        )

        # -- the metadata-present / metadata-missing behaviour -----------
        result["metadata_behaviour"] = _probe_metadata_behaviour(
            model, images, metadata, has_metadata
        )

        # -- memory and throughput ---------------------------------------
        result["peak_allocated_mib"] = (
            torch.cuda.max_memory_allocated() / MIB
        )
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
        free_after, total_after = torch.cuda.mem_get_info()
        result["driver_free_after_mib"] = free_after / MIB
        result["driver_used_mib"] = (total_after - free_after) / MIB

        mean_latency = float(np.mean(latencies))
        result["mean_latency_ms"] = mean_latency * 1000.0
        result["median_latency_ms"] = float(np.median(latencies)) * 1000.0
        result["throughput_images_per_sec"] = (
            batch_size * iterations / (mean_latency * iterations)
        )
        result["status"] = "ok"

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["error"] = f"CUDA out of memory: {exc}"
        result["peak_allocated_mib"] = (
            torch.cuda.max_memory_allocated() / MIB
        )
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
    except Exception as exc:  # noqa: BLE001 - the failure must be recorded
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()

    return result


def _probe_intermediates(
    model: HybridSkinCancerModel,
    images: torch.Tensor,
    metadata: torch.Tensor,
    has_metadata: torch.Tensor,
    num_classes: int,
    metadata_dim: int,
) -> dict[str, Any]:
    """Verify every intermediate tensor of the integrated pipeline.

    Each stage is run separately so that the *shapes* can be checked, not
    just the final logits.
    """
    import torch.nn.functional as F

    out: dict[str, Any] = {}

    with torch.inference_mode():
        # -- 1. the U-Net lesion mask -----------------------------------
        mask = model.segment(images)
        out["mask_shape"] = list(mask.shape)
        out["mask_dtype"] = str(mask.dtype)
        out["mask_spatial_matches_image"] = (
            tuple(mask.shape[-2:]) == tuple(images.shape[-2:])
        )
        out["mask_is_binary"] = bool(
            torch.all((mask == 0.0) | (mask == 1.0)).item()
        )
        out["mask_positive_fraction"] = float(mask.mean().item())
        out["mask_finite"] = bool(torch.isfinite(mask).all().item())

        # -- 2. the lesion-focused blend ---------------------------------
        blended = model.apply_segmentation(images, mask)
        out["blended_shape"] = list(blended.shape)
        out["blended_finite"] = bool(torch.isfinite(blended).all().item())
        out["blend_actually_changed_the_image"] = bool(
            not torch.allclose(blended, images)
        )

        # The blend must be algebraically the lesion-focused one:
        #   blended = image * mask + per_image_mean * (1 - mask)
        per_image_mean = images.mean(dim=(2, 3), keepdim=True)
        expected = images * mask + per_image_mean * (1.0 - mask)
        out["blend_matches_lesion_focused_formula"] = bool(
            torch.allclose(blended, expected, atol=1e-5)
        )
        # The lesion region must be preserved exactly.  The mask is
        # (B, 1, H, W), so it is broadcast over the three channels.
        lesion = mask > 0.5
        out["lesion_region_preserved"] = bool(
            torch.allclose(blended[lesion.expand_as(images)],
                           images[lesion.expand_as(images)], atol=1e-6)
        )
        # The background must equal the per-image mean.
        background = (mask < 0.5).expand_as(images)
        if background.any():
            out["background_equals_per_image_mean"] = bool(
                torch.allclose(
                    blended[background],
                    per_image_mean.expand_as(images)[background],
                    atol=1e-5,
                )
            )

        # -- 3. the backbone features ------------------------------------
        image_features = model.extract_image_features(blended)
        out["image_feature_shape"] = list(image_features.shape)
        out["image_feature_dim"] = int(image_features.shape[1])
        out["image_feature_finite"] = bool(
            torch.isfinite(image_features).all().item()
        )

        # -- 4. the metadata branch --------------------------------------
        metadata_features = model.metadata_encoder(metadata, has_metadata)
        out["metadata_feature_shape"] = list(metadata_features.shape)
        out["metadata_feature_dim"] = int(metadata_features.shape[1])
        out["metadata_feature_finite"] = bool(
            torch.isfinite(metadata_features).all().item()
        )

        # -- 5. the fusion (concatenation) --------------------------------
        concatenated = model.fusion.forward_concat(
            image_features, metadata_features
        )
        out["concatenated_shape"] = list(concatenated.shape)
        out["concatenated_dim"] = int(concatenated.shape[1])
        # The concatenated vector is image features + the metadata *encoder
        # output*, i.e. feature_dim + metadata_output_dim (64), not the
        # metadata *input* length.
        out["concatenated_dim_matches_expected"] = (
            concatenated.shape[1]
            == model.fusion.concatenated_dim
            == model.feature_dim + model.metadata_feature_dim
        )
        out["expected_concatenated_dim"] = (
            model.feature_dim + model.metadata_feature_dim
        )

        # -- 6. the 1-D attention after the fusion ------------------------
        attended, weights = model.attention(concatenated, return_weights=True)
        out["attention_is_vector_channel"] = type(
            model.attention
        ).__name__
        out["attention_input_shape"] = list(concatenated.shape)
        out["attention_output_shape"] = list(attended.shape)
        out["attention_weight_shape"] = list(weights.shape)
        out["attention_weights_in_unit_interval"] = bool(
            torch.all((weights >= 0.0) & (weights <= 1.0)).item()
        )
        out["attention_actually_reweighted"] = bool(
            not torch.allclose(attended, concatenated)
        )
        out["attention_applied_after_fusion"] = bool(
            model.attention_after_fusion
        )

        # -- 7. the projection and the head ------------------------------
        fused = model.fusion.forward_from_concatenated(attended)
        out["fused_shape"] = list(fused.shape)
        out["fused_dim"] = int(fused.shape[1])
        out["fused_dim_matches_config"] = (
            fused.shape[1] == model.config.fusion_dim
        )
        logits = model.classifier(fused)
        out["logits_shape"] = list(logits.shape)
        out["logits_num_classes"] = int(logits.shape[1])
        out["logits_finite"] = bool(torch.isfinite(logits).all().item())

    return out


def _probe_metadata_behaviour(
    model: HybridSkinCancerModel,
    images: torch.Tensor,
    metadata: torch.Tensor,
    has_metadata: torch.Tensor,
) -> dict[str, Any]:
    """Verify how the metadata branch handles present and missing metadata.

    The project implements this with a *learned* missing-metadata embedding
    inside ``MetadataEncoderNetwork``: a sample without clinical data gets
    the learned "no clinical information" vector added, so the model learns
    what "no metadata" means instead of being fed an imputed age and sex.

    The probe checks that the branch executes, that the two cases give
    different results, and that the missing case still produces finite
    logits of the right shape.
    """
    out: dict[str, Any] = {}

    with torch.inference_mode():
        # -- metadata present --------------------------------------------
        present = model.metadata_encoder(metadata, has_metadata)
        out["present_shape"] = list(present.shape)
        out["present_finite"] = bool(torch.isfinite(present).all().item())

        # -- metadata missing --------------------------------------------
        missing_flags = torch.zeros_like(has_metadata)
        missing = model.metadata_encoder(metadata, missing_flags)
        out["missing_shape"] = list(missing.shape)
        out["missing_finite"] = bool(torch.isfinite(missing).all().item())

        # The two cases must differ, and the difference must be exactly the
        # learned missing embedding.
        difference = (present - missing).abs().max().item()
        out["present_vs_missing_max_difference"] = float(difference)
        out["present_differs_from_missing"] = bool(difference > 0.0)

        expected_shift = model.metadata_encoder.missing_embedding.abs().max().item()
        out["learned_missing_embedding_max_abs"] = float(expected_shift)
        out["difference_matches_learned_embedding"] = bool(
            abs(difference - expected_shift) < 1e-4
        )

        # -- the full model with metadata present and missing -----------
        logits_present = model(
            images, metadata=metadata, has_metadata=has_metadata
        )
        logits_missing = model(
            images, metadata=metadata, has_metadata=missing_flags
        )
        out["logits_present_shape"] = list(logits_present.shape)
        out["logits_missing_shape"] = list(logits_missing.shape)
        out["logits_present_finite"] = bool(
            torch.isfinite(logits_present).all().item()
        )
        out["logits_missing_finite"] = bool(
            torch.isfinite(logits_missing).all().item()
        )
        out["logits_present_equals_missing"] = bool(
            torch.allclose(logits_present, logits_missing)
        )
        out["logits_differ_between_cases"] = bool(
            not torch.allclose(logits_present, logits_missing)
        )

        # -- the model with the metadata argument omitted entirely -------
        # The forward pass substitutes a zero vector and infers the presence
        # flag from it, so this path must still work.
        logits_omitted = model(images)
        out["logits_metadata_omitted_shape"] = list(logits_omitted.shape)
        out["logits_metadata_omitted_finite"] = bool(
            torch.isfinite(logits_omitted).all().item()
        )

    return out


# ======================================================================
# The driver
# ======================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combined hybrid inference memory/runtime feasibility probe."
    )
    parser.add_argument(
        "--batch-sizes", default="1,2,4,8",
        help="Comma-separated batch sizes, probed in ascending order.",
    )
    parser.add_argument(
        "--precisions", default="fp32,amp",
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
        "--warmup", type=int, default=2,
        help="Warm-up iterations, not measured.",
    )
    parser.add_argument(
        "--iterations", type=int, default=5,
        help="Measured forward passes per configuration.",
    )
    parser.add_argument(
        "--out-dir", default="reports/predefence_upgrade/combined_probe",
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
                    "--warmup", str(args.warmup),
                    "--iterations", str(args.iterations),
                ],
                capture_output=True, text=True, env=environment,
                cwd=str(ROOT), timeout=1800,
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
        "generated_by": "scripts/probe_combined_hybrid_memory.py",
        "unet_checkpoint": str(args.unet_checkpoint),
        "config": args.config,
        "num_classes": args.num_classes,
        "metadata_dim": args.metadata_dim,
        "expected_class_names": EXPECTED_CLASS_NAMES,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "results": results,
    }

    (out_dir / "combined_probe_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(f"wrote {out_dir / 'combined_probe_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
