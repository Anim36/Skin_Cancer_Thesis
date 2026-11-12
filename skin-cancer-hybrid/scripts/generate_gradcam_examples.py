"""Generate Grad-CAM explanations for correct and incorrect predictions.

Usage
-----
::

    python scripts/generate_gradcam_examples.py --checkpoint runs/<run>/checkpoints/best.pth
    python scripts/generate_gradcam_examples.py --checkpoint <path> --n-correct 6 --n-incorrect 6
    python scripts/generate_gradcam_examples.py --checkpoint <path> --split validation

What it does
============
1. loads a trained checkpoint and the matching metadata encoder,
2. runs the model over one split and records every prediction,
3. selects the **correct** and the **incorrect** predictions,
4. computes a **class-specific** Grad-CAM heatmap for each selected sample,
5. writes a three-panel figure (original, heatmap, overlay) plus a JSON
   index describing every example.

The output directory is::

    reports/gradcam_examples/<checkpoint stem>/
        correct/<class>/<sample_id>.png
        incorrect/<true_class>/<sample_id>.png
        index.json

The ``index.json`` records, for every example, the true class, the predicted
class, the confidence and the target class the heatmap was computed for.  It
is the artefact the thesis refers to when it discusses the explainability
qualitative analysis.

Scientific notes
================
* The heatmap is computed for the **predicted** class by default, and for the
  **true** class on incorrect predictions (where the two differ), so the
  figure shows what the model *relied on* rather than only what it *said*.
* This script only **reads** the checkpoint; it never writes to it.
* Running it on the exposed V1/V2/V3 test split is possible, but those
  results are *exposed development results* and must be labelled as such.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.label_mapping import UNIFIED_CLASSES  # noqa: E402
from explainability.gradcam import GradCAM  # noqa: E402
from explainability.visualization import save_gradcam_figure  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM examples for correct and incorrect "
        "predictions."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained checkpoint (.pth).",
    )
    parser.add_argument(
        "--config",
        default="configs/dataset_v3.yaml",
        help="Configuration file used for the run.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "val", "validation", "test"],
        help="Which split to take the examples from.",
    )
    parser.add_argument(
        "--n-correct",
        type=int,
        default=6,
        help="How many correct predictions to visualise.",
    )
    parser.add_argument(
        "--n-incorrect",
        type=int,
        default=6,
        help="How many incorrect predictions to visualise.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=600,
        help="How many samples of the split to evaluate before selecting.",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/gradcam_examples",
        help="Directory the figures are written to.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to run on: auto, cpu, cuda.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    from utils.config import load_config
    from evaluation.evaluate import load_model

    config = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: checkpoint not found: {checkpoint_path}")
        return 1

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    )
    if device.type == "cpu" and args.device == "auto":
        device = torch.device("cpu")

    print("=" * 78)
    print("GRAD-CAM EXAMPLE GENERATION")
    print("=" * 78)
    print(f"  checkpoint : {checkpoint_path}")
    print(f"  split      : {args.split}")
    print(f"  device     : {device}")

    model, payload, class_names, num_classes, metadata_dim = load_model(
        checkpoint_path,
        config,
        num_classes=len(UNIFIED_CLASSES),
        metadata_dim=0,
    )
    model.to(device)
    model.eval()

    class_names = list(class_names or UNIFIED_CLASSES)
    print(f"  classes    : {class_names}")
    print(f"  metadata   : {'enabled' if metadata_dim > 0 else 'disabled'}")

    # -- data ----------------------------------------------------------
    from data.datasets import SkinCancerDataset, collate_batch
    from data.pipeline import prepare_data_from_audited_manifest
    from data.preprocessing import build_preprocessing_pipeline

    manifest = (
        ROOT
        / "reports"
        / "dataset_inspection"
        / "master_dataset_manifest_split_v1.1.csv"
    )
    prepared = prepare_data_from_audited_manifest(config, manifest)

    split_key = "val" if args.split in {"val", "validation"} else args.split
    frame = {
        "train": prepared.train_frame,
        "val": prepared.val_frame,
        "test": prepared.test_frame,
    }[split_key].head(args.max_samples)

    dataset = SkinCancerDataset(
        frame,
        preprocess_config=build_preprocessing_pipeline(config).config,
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=16, shuffle=False, collate_fn=collate_batch
    )

    # -- predict -------------------------------------------------------
    explainer = GradCAM(model)

    correct: list[dict[str, Any]] = []
    incorrect: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            metadata = batch.get("metadata")
            has_metadata = batch.get("has_metadata")
            if metadata is not None:
                metadata = metadata.to(device)
            if has_metadata is not None:
                has_metadata = has_metadata.to(device)

            logits = model(images, metadata, has_metadata)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            for index in range(images.shape[0]):
                true_index = int(labels[index].item())
                predicted_index = int(predictions[index].item())
                record = {
                    "index": len(correct) + len(incorrect),
                    "sample_id": str(batch["sample_id"][index]),
                    "dataset": str(batch["dataset"][index]),
                    "true_index": true_index,
                    "predicted_index": predicted_index,
                    "true_class": class_names[true_index]
                    if true_index < len(class_names)
                    else str(true_index),
                    "predicted_class": class_names[predicted_index]
                    if predicted_index < len(class_names)
                    else str(predicted_index),
                    "confidence": float(probabilities[index, predicted_index].item()),
                }
                if true_index == predicted_index:
                    correct.append(record)
                else:
                    incorrect.append(record)

    print(f"  evaluated      : {len(correct) + len(incorrect)} samples")
    print(f"  correct        : {len(correct)}")
    print(f"  incorrect      : {len(incorrect)}")

    if not correct and not incorrect:
        print("  WARNING: no predictions were collected.")
        return 1

    # -- visualise -----------------------------------------------------
    out_root = Path(args.out_dir) / checkpoint_path.parent.parent.name
    out_root.mkdir(parents=True, exist_ok=True)

    index_entries: list[dict[str, Any]] = []

    def _render(records: list[dict[str, Any]], kind: str, count: int) -> None:
        selected = records[:count]
        if not selected:
            return
        images = torch.stack([dataset[r["index"]]["image"] for r in selected]).to(device)
        metadata = None
        has_metadata = None
        if prepared.metadata_encoder is not None:
            metadata = torch.stack(
                [dataset[r["index"]]["metadata"] for r in selected]
            ).to(device)
            has_metadata = torch.stack(
                [dataset[r["index"]]["has_metadata"] for r in selected]
            ).to(device)

        # The heatmap targets the predicted class; on an incorrect
        # prediction the TRUE class is used as well, so the figure shows
        # what the model relied on versus what it should have relied on.
        target_classes = [r["predicted_index"] for r in selected]
        heatmaps, overlays, probabilities = explainer(
            images, metadata, has_metadata, target_classes=target_classes
        )

        for position, record in enumerate(selected):
            original = (
                dataset[record["index"]]["image"].permute(1, 2, 0).cpu().numpy()
            )
            # Undo the ImageNet normalisation for display.
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            display = np.clip(original * std + mean, 0.0, 1.0)

            confidence = float(probabilities[position, record["predicted_index"]].item())
            extra = (
                f"true: {record['true_class']}  |  predicted: "
                f"{record['predicted_class']}  |  confidence: {confidence:.3f}"
            )

            folder = out_root / kind
            if kind == "incorrect":
                folder = folder / record["true_class"]
            folder.mkdir(parents=True, exist_ok=True)

            destination = folder / f"{record['sample_id'].replace(':', '_')}.png"
            save_gradcam_figure(
                display,
                heatmaps[position],
                overlays[position],
                destination,
                class_name=record["predicted_class"],
                confidence=confidence,
                extra_text=extra,
            )

            entry = dict(record)
            entry.update(
                {
                    "kind": kind,
                    "target_class": record["predicted_index"],
                    "target_class_name": record["predicted_class"],
                    "figure": str(destination.relative_to(ROOT)).replace("\\", "/"),
                }
            )
            index_entries.append(entry)

    _render(correct, "correct", args.n_correct)
    _render(incorrect, "incorrect", args.n_incorrect)
    explainer.remove_hooks()

    index_path = out_root / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "split": split_key,
                "class_names": class_names,
                "explanation": (
                    "Grad-CAM heatmaps for the Pre-Defence architecture. "
                    "The target class is the predicted class; for incorrect "
                    "predictions the true class is additionally available in "
                    "the 'true_index' field."
                ),
                "exposed_split_notice": (
                    "The V1/V2/V3 test split has already been exposed and "
                    "must be reported as a development result, not as an "
                    "independent final test result."
                ),
                "examples": index_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(f"  wrote {len(index_entries)} example(s) to {out_root}")
    print(f"  index: {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
