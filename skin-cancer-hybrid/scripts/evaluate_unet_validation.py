"""Evaluate a trained U-Net segmenter on its validation split.

This script performs **evaluation only**.  It never trains, never fine-tunes,
never constructs an optimiser and never runs a backward pass.  The model is
put into ``eval()`` mode and every forward pass runs inside
``torch.inference_mode()``.

The data it reads is restricted to the validation partition of the
segmentation split artifact.  The reserved classification holdout and the
classification test split are never opened.

The metrics and the binarisation threshold are the ones the training loop
uses (``evaluation.segmentation_metrics`` with a threshold of 0.5); nothing
here re-derives or re-tunes them.

Outputs
-------
``per_image_metrics.csv``
    One row per validation image: the Dice, IoU, pixel accuracy, sensitivity
    and specificity, plus the mask geometry that the failure analysis uses.
``summary.json``
    The aggregate statistics over the validation partition.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.augmentation import AugmentationConfig  # noqa: E402
from data.datasets import SegmentationDataset  # noqa: E402
from evaluation.segmentation_metrics import compute_segmentation_metrics  # noqa: E402
from models.unet import UNet  # noqa: E402
from utils.config import load_config  # noqa: E402

# The binarisation threshold the training loop uses.  It is a constant of the
# project, not a tuned parameter: the loss, the early-stopping monitor and
# the reported validation metrics all use 0.5.
THRESHOLD = 0.5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained U-Net on the validation split."
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path.")
    parser.add_argument(
        "--split-file",
        default="data/splits/segmentation_split_v1.csv",
        help="The segmentation split artifact.",
    )
    parser.add_argument(
        "--split", default="val", choices=["val"],
        help="Which partition to evaluate.  Only the validation partition "
             "is permitted: the classification holdout and the "
             "classification test split must never be touched.",
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory for the CSV and the JSON."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=8)
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def build_model_from_payload(payload: dict[str, Any]) -> UNet:
    """Rebuild the U-Net exactly as the checkpoint stores it."""
    config = payload.get("config") or {}
    segmentation = config.get("segmentation", {}) or {}
    return UNet(
        in_channels=int(segmentation.get("in_channels", 3)),
        out_channels=int(segmentation.get("out_channels", 1)),
        base_channels=int(segmentation.get("base_channels", 32)),
        depth=int(segmentation.get("depth", 4)),
        bilinear=bool(segmentation.get("bilinear", True)),
        attention=bool(segmentation.get("attention", True)),
        deep_supervision=bool(segmentation.get("deep_supervision", False)),
    )


def mask_geometry(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Geometry that the failure analysis needs.

    ``area_ratio`` is the predicted area over the ground-truth area.  Values
    above 1 mean the prediction is larger than the annotation
    (over-segmentation), values below 1 mean it is smaller
    (under-segmentation).  ``precision`` is the share of the predicted
    pixels that are true positives, so a low precision with a low
    area_ratio indicates over-segmentation, and a low recall with a low
    area_ratio indicates under-segmentation.
    """
    pred = prediction.astype(bool)
    true = target.astype(bool)
    intersection = float(np.sum(pred & true))
    pred_area = float(pred.sum())
    true_area = float(true.sum())

    precision = intersection / pred_area if pred_area > 0 else 0.0
    recall = intersection / true_area if true_area > 0 else 0.0

    # A morphological measure of how much the prediction bleeds outside the
    # annotation, independent of the lesion size.
    false_positive = pred_area - intersection
    false_negative = true_area - intersection

    return {
        "pred_area_pixels": pred_area,
        "true_area_pixels": true_area,
        "area_ratio": (
            pred_area / true_area if true_area > 0 else float("nan")
        ),
        "precision": precision,
        "recall": recall,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "boundary_error_pixels": false_positive + false_negative,
    }


def main() -> int:
    args = build_parser().parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)

    # ---- the checkpoint ----------------------------------------------
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model_from_payload(payload)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    checkpoint_epoch = payload.get("epoch")
    checkpoint_best_dice = payload.get("best_dice")
    checkpoint_metrics = payload.get("metrics") or {}
    image_size = int(payload.get("image_size", 224))

    # ---- the validation partition -----------------------------------
    split_path = ROOT / args.split_file
    split_frame = pd.read_csv(split_path, keep_default_na=False, dtype=str)
    val_rows = split_frame[split_frame["split"] == args.split].reset_index(drop=True)
    if val_rows.empty:
        raise RuntimeError(f"the split file holds no '{args.split}' rows")

    config = load_config(ROOT / args.config, root=ROOT)
    dataset = SegmentationDataset(
        val_rows,
        image_size=image_size,
        train=False,
        augmentation_config=AugmentationConfig.from_config(config),
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(config.get("hardware.num_workers", 4)),
        pin_memory=bool(config.get("hardware.pin_memory", True)),
    )

    # ---- inference ----------------------------------------------------
    rows: list[dict[str, Any]] = []
    index = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            logits = model(images)
            if isinstance(logits, list):
                logits = logits[0]
            probabilities = torch.sigmoid(logits).cpu().numpy()
            targets = batch["mask"].cpu().numpy()

            for offset in range(probabilities.shape[0]):
                probability_map = probabilities[offset, 0]
                target_map = targets[offset, 0]
                prediction = (probability_map > THRESHOLD)

                metrics = compute_segmentation_metrics(
                    prediction, target_map, threshold=THRESHOLD
                )
                geometry = mask_geometry(prediction, target_map)

                row: dict[str, Any] = {
                    "index": index,
                    "image_id": str(batch["sample_id"][offset]),
                    "image_path": str(val_rows.iloc[index]["image_path"]),
                    "mask_path": str(val_rows.iloc[index]["mask_path"]),
                    "dice": float(metrics["dice"]),
                    "iou": float(metrics["iou"]),
                    "pixel_accuracy": float(metrics["pixel_accuracy"]),
                    "sensitivity": float(metrics["sensitivity"]),
                    "specificity": float(metrics["specificity"]),
                    "true_positive_ratio": float(
                        np.sum(prediction & (target_map > 0.5))
                    ),
                    "mean_probability_in_true": float(
                        probability_map[target_map > 0.5].mean()
                    ) if np.any(target_map > 0.5) else float("nan"),
                    "mean_probability_out_true": float(
                        probability_map[target_map <= 0.5].mean()
                    ) if np.any(target_map <= 0.5) else float("nan"),
                }
                row.update(geometry)
                rows.append(row)
                index += 1

    frame = pd.DataFrame(rows)

    # ---- the empty-mask handling --------------------------------------
    # The project treats a mask with a positive ratio below
    # ``segmentation_preprocessing.min_positive_ratio`` as invalid, and a
    # mask covering the whole image as invalid too.  This records how many
    # validation masks fall into those categories, and how the metric
    # functions behave for them.
    preprocessing = config.get("segmentation_preprocessing", {}) or {}
    min_positive_ratio = float(preprocessing.get("min_positive_ratio", 0.005))
    max_positive_ratio = float(preprocessing.get("max_positive_ratio", 0.95))

    positive_ratios = frame["true_area_pixels"] / float(image_size * image_size)
    frame["true_positive_ratio_of_image"] = positive_ratios
    frame["flagged_invalid_mask"] = (
        (positive_ratios < min_positive_ratio)
        | (positive_ratios > max_positive_ratio)
    )
    frame["empty_prediction"] = frame["pred_area_pixels"] == 0
    frame["empty_ground_truth"] = frame["true_area_pixels"] == 0

    # ---- the summary ---------------------------------------------------
    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_best_dice": checkpoint_best_dice,
        "checkpoint_metrics": checkpoint_metrics,
        "split_file": str(split_path),
        "split": args.split,
        "n_images": int(len(frame)),
        "threshold": THRESHOLD,
        "image_size": image_size,
        "device": str(device),
        "metrics": {
            name: {
                "mean": float(frame[name].mean()),
                "median": float(frame[name].median()),
                "std": float(frame[name].std()),
                "min": float(frame[name].min()),
                "max": float(frame[name].max()),
                "p05": float(frame[name].quantile(0.05)),
                "p25": float(frame[name].quantile(0.25)),
                "p75": float(frame[name].quantile(0.75)),
                "p95": float(frame[name].quantile(0.95)),
            }
            for name in (
                "dice", "iou", "pixel_accuracy", "sensitivity", "specificity",
            )
        },
        "empty_mask_handling": {
            "n_empty_ground_truth": int(frame["empty_ground_truth"].sum()),
            "n_empty_prediction": int(frame["empty_prediction"].sum()),
            "n_flagged_invalid_mask": int(frame["flagged_invalid_mask"].sum()),
            "min_positive_ratio": min_positive_ratio,
            "max_positive_ratio": max_positive_ratio,
            "dice_of_empty_ground_truth": [
                float(value)
                for value in frame.loc[
                    frame["empty_ground_truth"], "dice"
                ].tolist()
            ],
        },
        "agreement_with_training_report": {
            "training_reported_val_dice": checkpoint_metrics.get("val_dice"),
            "training_reported_val_iou": checkpoint_metrics.get("val_iou"),
            "per_image_mean_dice": float(frame["dice"].mean()),
            "per_image_mean_iou": float(frame["iou"].mean()),
        },
    }

    frame.to_csv(output_dir / "per_image_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, default=str))
    print()
    print(f"wrote {output_dir / 'per_image_metrics.csv'}")
    print(f"wrote {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
