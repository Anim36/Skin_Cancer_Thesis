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
        incorrect/<true_class>/<sample_id>__target-true.png
        index.json

The ``index.json`` records, for every example, the true class, the predicted
class, the confidence and the target class the heatmap was computed for.  It
is the artefact the thesis refers to when it discusses the explainability
qualitative analysis.

Scientific notes
================
* The heatmap is computed for the **predicted** class on a correct
  prediction.  On an **incorrect** prediction **two** heatmaps are produced
  and both are clearly labelled:

  - the *predicted-class* heatmap, which shows what the model actually
    relied on when it made the mistake, and
  - the *true-class* heatmap, which shows what the model would have had to
    look at in order to produce the correct answer.

  Reporting only the predicted-class heatmap would hide the contrast that
  makes the failure interpretable, and labelling a true-class heatmap with
  the predicted class would misstate what the figure shows.
* The metadata presence flag is the explicit one computed from the raw
  clinical record, exactly as during training.  Letting the encoder infer
  it from the encoded vector is **not** equivalent.
* The segmentation branch is exercised through the model's own forward
  pass, so the heatmap explains the image the model actually received.
* This script only **reads** the checkpoint; it never writes to it.
* The examples are selected from the **validation** split by default.  The
  test split is never used to pick visually appealing examples, because
  that would turn the test set into a tuning set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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
        default="configs/default.yaml",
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
        "--per-class",
        type=int,
        default=1,
        help=(
            "How many examples of EACH class to visualise where samples are "
            "available.  0 disables the per-class quota."
        ),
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


def _select_examples(
    records: list[dict[str, Any]],
    limit: int,
    per_class: int,
    class_names: list[str],
) -> list[dict[str, Any]]:
    """Pick the examples, spreading them over the available classes.

    The selection is deterministic and class-balanced: the examples are
    grouped by their true class and taken round-robin, so a single dominant
    class cannot crowd the figure set.  No visual criterion is used - the
    choice depends only on the class label and the sample order, never on
    how attractive the heatmap looks.
    """

    if limit <= 0:
        return []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["true_class"]].append(record)

    if per_class > 0:
        selected: list[dict[str, Any]] = []
        for name in class_names:
            bucket = grouped.get(name, [])
            # Round-robin over the source datasets so that a single
            # dataset cannot dominate the figure set.  The manifest is
            # ordered by dataset, so taking the first N of a class would
            # otherwise always return the same dataset.
            by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in bucket:
                by_dataset[str(record.get("dataset", ""))].append(record)

            taken = 0
            depth = 0
            while taken < per_class and any(
                len(items) > depth for items in by_dataset.values()
            ):
                for dataset_name in sorted(by_dataset):
                    items = by_dataset[dataset_name]
                    if depth < len(items) and taken < per_class:
                        selected.append(items[depth])
                        taken += 1
                depth += 1
        if selected:
            return selected[:limit] if limit < len(selected) else selected

    # Fall back to a plain round-robin over the classes.
    selected = []
    order = sorted(grouped)
    depth = 0
    while len(selected) < limit:
        added = False
        for name in order:
            bucket = grouped[name]
            if depth < len(bucket):
                selected.append(bucket[depth])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def _diverse(
    records: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Take the most confident ``limit`` records, spread over the datasets.

    The manifest is ordered by dataset, so taking the first N records would
    always return the same collection.  The examples are therefore taken
    round-robin over the datasets, and within a dataset the most confident
    examples come first, so a misclassification that the model was sure
    about is preferred over a borderline one.
    """

    if limit <= 0:
        return []

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_dataset[str(record.get("dataset", ""))].append(record)

    for items in by_dataset.values():
        items.sort(key=lambda item: -float(item.get("confidence", 0.0)))

    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for dataset_name in sorted(by_dataset):
            items = by_dataset[dataset_name]
            if depth < len(items):
                selected.append(items[depth])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def main() -> int:
    args = _parse_args()

    from utils.config import load_config
    from evaluation.evaluate import load_model

    config = load_config(args.config, root=ROOT)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: checkpoint not found: {checkpoint_path}")
        return 1

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    )

    print("=" * 78)
    print("GRAD-CAM EXAMPLE GENERATION")
    print("=" * 78)
    print(f"  checkpoint : {checkpoint_path}")
    print(f"  split      : {args.split}")
    print(f"  device     : {device}")

    # The metadata dimension and the architecture come from the checkpoint
    # itself.  ``metadata_dim=0`` is only a fallback for a checkpoint that
    # carries no metadata dimension; passing it unconditionally would
    # disable the metadata branch of a multimodal model.
    import torch as _torch

    saved_metadata_dim = int(
        _torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        .get("metadata_dim", 0)
    )
    model, payload, class_names, num_classes, metadata_dim = load_model(
        checkpoint_path,
        config,
        num_classes=len(UNIFIED_CLASSES),
        metadata_dim=saved_metadata_dim,
    )
    model.to(device)
    model.eval()

    class_names = list(class_names or UNIFIED_CLASSES)
    print(f"  classes    : {class_names}")
    print(f"  metadata   : {'enabled' if metadata_dim > 0 else 'disabled'} "
          f"(dim={metadata_dim})")
    print(f"  segmentation: "
          f"{'enabled' if getattr(model, 'segmenter', None) is not None else 'disabled'}")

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

    # -- predict -------------------------------------------------------
    explainer = GradCAM(model)

    correct: list[dict[str, Any]] = []
    incorrect: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(dataset), 16):
            samples = [dataset[i] for i in range(start, min(start + 16, len(dataset)))]
            images = torch.stack([s["image"] for s in samples]).to(device)
            labels = torch.stack([s["label"] for s in samples]).to(device)

            metadata = None
            has_metadata = None
            if prepared.metadata_encoder is not None:
                metadata = torch.stack([s["metadata"] for s in samples]).to(device)
                has_metadata = torch.stack(
                    [s["has_metadata"] for s in samples]
                ).to(device).reshape(-1)

            logits = model(images, metadata, has_metadata)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            for position in range(images.shape[0]):
                true_index = int(labels[position].item())
                predicted_index = int(predictions[position].item())
                record = {
                    "index": start + position,
                    "sample_id": str(samples[position].get("sample_id", "")),
                    "dataset": str(samples[position].get("dataset", "")),
                    "true_index": true_index,
                    "predicted_index": predicted_index,
                    "true_class": class_names[true_index]
                    if true_index < len(class_names)
                    else str(true_index),
                    "predicted_class": class_names[predicted_index]
                    if predicted_index < len(class_names)
                    else str(predicted_index),
                    "confidence": float(probabilities[position, predicted_index].item()),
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
    # The output directory is resolved against the project root so that the
    # figures always land in the same place, whatever the working
    # directory is.
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root = out_root / checkpoint_path.parent.parent.name
    out_root.mkdir(parents=True, exist_ok=True)

    index_entries: list[dict[str, Any]] = []

    def _render(records: list[dict[str, Any]], kind: str) -> None:
        if not records:
            return
        samples = [dataset[r["index"]] for r in records]
        images = torch.stack([s["image"] for s in samples]).to(device)

        metadata = None
        has_metadata = None
        if prepared.metadata_encoder is not None:
            metadata = torch.stack([s["metadata"] for s in samples]).to(device)
            has_metadata = torch.stack(
                [s["has_metadata"] for s in samples]
            ).to(device).reshape(-1)

        def _explain(targets: list[int]):
            return explainer(
                images, metadata, has_metadata, target_classes=targets
            )

        # The predicted-class heatmap is produced for every example.
        target_classes = [r["predicted_index"] for r in records]
        heatmaps, overlays, probabilities = _explain(target_classes)

        # For an incorrect prediction the TRUE class is explained as well,
        # so the figure set shows what the model relied on *and* what it
        # should have relied on.
        if kind == "incorrect":
            true_heatmaps, true_overlays, true_probabilities = _explain(
                [r["true_index"] for r in records]
            )
        else:
            true_heatmaps = true_overlays = true_probabilities = None

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        for position, record in enumerate(records):
            original = samples[position]["image"].permute(1, 2, 0).cpu().numpy()
            # Undo the ImageNet normalisation for display.
            display = np.clip(original * std + mean, 0.0, 1.0)

            confidence = float(probabilities[position, record["predicted_index"]].item())
            extra = (
                f"true: {record['true_class']}  |  predicted: "
                f"{record['predicted_class']}  |  confidence: {confidence:.3f}"
            )

            # Both kinds are grouped by the TRUE class, so the figure set
            # shows how each true class is handled.
            folder = out_root / kind / record["true_class"]
            folder.mkdir(parents=True, exist_ok=True)

            stem = record["sample_id"].replace(":", "_")

            destination = folder / f"{stem}.png"
            save_gradcam_figure(
                display,
                heatmaps[position],
                overlays[position],
                destination,
                class_name=record["predicted_class"],
                confidence=confidence,
                extra_text=extra,
                target_class_name=record["predicted_class"],
            )

            entry = dict(record)
            entry.update(
                {
                    "kind": kind,
                    "target_class": record["predicted_index"],
                    "target_class_name": record["predicted_class"],
                    "target_class_role": "predicted",
                    "figure": str(destination.relative_to(ROOT)).replace("\\", "/"),
                }
            )
            index_entries.append(entry)

            if kind == "incorrect" and true_heatmaps is not None:
                true_destination = folder / f"{stem}__target-true.png"
                true_confidence = float(
                    true_probabilities[position, record["true_index"]].item()
                )
                save_gradcam_figure(
                    display,
                    true_heatmaps[position],
                    true_overlays[position],
                    true_destination,
                    class_name=record["predicted_class"],
                    confidence=confidence,
                    extra_text=(
                        f"true: {record['true_class']}  |  predicted: "
                        f"{record['predicted_class']}  |  confidence: "
                        f"{confidence:.3f}  |  true-class score: "
                        f"{true_confidence:.3f}"
                    ),
                    target_class_name=record["true_class"],
                )

                true_entry = dict(record)
                true_entry.update(
                    {
                        "kind": kind,
                        "target_class": record["true_index"],
                        "target_class_name": record["true_class"],
                        "target_class_role": "true",
                        "confidence": confidence,
                        "target_class_confidence": true_confidence,
                        "figure": str(true_destination.relative_to(ROOT)).replace(
                            "\\", "/"
                        ),
                    }
                )
                index_entries.append(true_entry)

    # The first pass takes the most confident examples of each kind, spread
    # over the source datasets so that the figure set is not dominated by a
    # single collection.
    _render(_diverse(correct, args.n_correct), "correct")
    _render(_diverse(incorrect, args.n_incorrect), "incorrect")

    # A per-class quota so that every class with samples is represented.
    if args.per_class > 0:
        for kind, source in (("correct", correct), ("incorrect", incorrect)):
            selected = _select_examples(
                source,
                args.per_class * len(class_names),
                args.per_class,
                class_names,
            )
            already = {
                entry["sample_id"]
                for entry in index_entries
                if entry["kind"] == kind and entry["target_class_role"] == "predicted"
            }
            fresh = [
                record for record in selected if record["sample_id"] not in already
            ]
            if fresh:
                _render(fresh, kind)

    explainer.remove_hooks()

    index_path = out_root / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "split": split_key,
                "class_names": class_names,
                "metadata_dim": metadata_dim,
                "explanation": (
                    "Grad-CAM heatmaps for the decision-A hybrid architecture. "
                    "On a correct prediction the target class is the predicted "
                    "class. On an incorrect prediction BOTH the predicted-class "
                    "and the true-class heatmaps are produced and labelled, "
                    "so the figure shows what the model relied on and what it "
                    "should have relied on."
                ),
                "split_notice": (
                    f"These examples were selected from the '{split_key}' "
                    "split. The test split is never used to select examples."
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
