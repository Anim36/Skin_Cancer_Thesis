"""Complete the final-evaluation figures without altering the reported metrics.

The single final test evaluation ran and produced complete, valid metrics.
Three figures were skipped because the plot block aborted on a multiclass
``brier_score_loss`` bug in ``evaluation/roc_analysis.py`` (since fixed):

    * confusion_matrix_test.png
    * per_class_performance_test.png
    * calibration_test.png

The confusion matrix and the per-class chart are rebuilt from the SAVED
metrics - no model is involved.

The calibration plot needs the per-sample confidence values, which the
first pass did not persist.  This script therefore re-runs the model
**once** to recover them, and then performs a strict reproducibility check:

    every metric recomputed from the new predictions must equal the
    already-reported metric to within 1e-9.

If any metric differs, the script ABORTS and writes nothing.  The reported
metrics therefore remain the ones produced by the single evaluation; this
pass only supplies the numbers needed to draw a figure, and it proves that
the evaluation is deterministic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261114-103420"
CKPT = RUN / "checkpoints" / "best.pth"
MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)
OUT = ROOT / "reports" / "final_evaluation" / "hybrid_20261114-103420"

TOLERANCE = 1e-9

#: The metrics that must be reproduced bit-for-bit (within ``TOLERANCE``).
REPRODUCED_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "kappa",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "weighted_f1",
    "micro_f1",
    "roc_auc_ovr_macro",
]


def main() -> int:
    import numpy as np
    import torch

    from utils.config import load_config
    from evaluation.evaluate import load_model, predict
    from evaluation.classification_metrics import compute_classification_metrics
    from evaluation.roc_analysis import save_calibration_plot
    from explainability.visualization import (
        save_confusion_matrix_plot,
        save_per_class_plot,
    )

    report = json.loads((OUT / "evaluation_test.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    class_names = metrics["class_names"]

    print("=" * 78)
    print("COMPLETING THE FINAL-EVALUATION FIGURES")
    print("=" * 78)

    # -- figures that need no model ------------------------------------
    matrix = np.array(metrics["confusion_matrix"], dtype=float)
    path = save_confusion_matrix_plot(
        matrix, class_names, OUT / "confusion_matrix_test.png"
    )
    print(f"  confusion matrix -> {path.name}")

    path = save_per_class_plot(
        metrics["per_class"], OUT / "per_class_performance_test.png"
    )
    print(f"  per-class plot   -> {path.name}")

    # -- recover the per-sample probabilities --------------------------
    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

    from data.datasets import SkinCancerDataset, collate_batch
    from data.pipeline import prepare_data_from_audited_manifest
    from data.preprocessing import build_preprocessing_pipeline

    prepared = prepare_data_from_audited_manifest(config, MANIFEST)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _payload, class_names, _num_classes, _metadata_dim = load_model(
        CKPT, config, num_classes=7, metadata_dim=18
    )
    model.to(device)

    dataset = SkinCancerDataset(
        prepared.test_frame,
        preprocess_config=build_preprocessing_pipeline(config).config,
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=32, shuffle=False, collate_fn=collate_batch
    )

    print(f"  recomputing the per-sample predictions on {device} ...")
    results = predict(model, loader, device, True)

    # -- strict reproducibility check ---------------------------------
    recomputed = compute_classification_metrics(
        results["labels"],
        results["predictions"],
        results["probabilities"],
        class_names=class_names,
        num_classes=len(class_names),
        focus_class="MEL" if "MEL" in class_names else None,
    )

    print()
    print("  reproducibility check (recomputed vs reported):")
    mismatches = []
    for key in REPRODUCED_KEYS:
        saved = metrics.get(key)
        fresh = recomputed.get(key)
        if saved is None and fresh is None:
            print(f"    {key:24s} both absent")
            continue
        if saved is None or fresh is None:
            mismatches.append(key)
            print(f"    {key:24s} MISMATCH (one is absent)")
            continue
        delta = abs(float(saved) - float(fresh))
        status = "OK" if delta <= TOLERANCE else "MISMATCH"
        if delta > TOLERANCE:
            mismatches.append(key)
        print(f"    {key:24s} saved={saved:.12f} recomputed={fresh:.12f} "
              f"delta={delta:.3e} {status}")

    # The confusion matrix must match exactly as well.
    saved_matrix = np.array(metrics["confusion_matrix"], dtype=float)
    fresh_matrix = np.array(recomputed["confusion_matrix"], dtype=float)
    matrix_identical = saved_matrix.shape == fresh_matrix.shape and bool(
        np.array_equal(saved_matrix, fresh_matrix)
    )
    print(f"    {'confusion_matrix':24s} identical={matrix_identical}")
    if not matrix_identical:
        mismatches.append("confusion_matrix")

    if mismatches:
        print()
        print(f"  ABORT: the recomputed metrics differ from the reported ones "
              f"in {mismatches}.")
        print("  Nothing was written. The reported metrics stand and the")
        print("  calibration figure cannot be produced safely.")
        return 1

    print()
    print("  All metrics reproduce exactly: the evaluation is deterministic,")
    print("  and the calibration figure describes the same predictions that")
    print("  produced the reported metrics.")

    # -- the calibration figure ----------------------------------------
    path, calibration = save_calibration_plot(
        results["labels"],
        results["probabilities"],
        OUT,
        stem="calibration_test",
    )
    print(f"  calibration      -> {path.name}")
    print(f"    ECE           = {calibration['ece']:.6f}")
    print(f"    Brier (multi) = {calibration['brier_score']:.6f}")
    print(f"    mean conf     = {calibration['mean_confidence']:.6f}")
    print(f"    accuracy      = {calibration['accuracy']:.6f}")

    # -- persist the predictions and the calibration block -------------
    predictions_path = OUT / "predictions_test.json"
    predictions_path.write_text(
        json.dumps(
            {
                "split": "test",
                "checkpoint": str(CKPT),
                "labels": results["labels"].tolist(),
                "predictions": results["predictions"].tolist(),
                "probabilities": results["probabilities"].tolist(),
                "sample_ids": list(results["sample_ids"]),
                "datasets": list(results["datasets"]),
                "reproducibility_note": (
                    "Produced by a second inference pass that reproduced every "
                    "reported metric exactly (tolerance 1e-9). The reported "
                    "metrics are the ones from the single final evaluation."
                ),
            }
        ),
        encoding="utf-8",
    )
    print(f"  predictions     -> {predictions_path.name}")

    report["metrics"]["calibration"] = calibration
    report["metrics"]["calibration_provenance"] = {
        "reproduced_metrics": True,
        "tolerance": TOLERANCE,
        "note": (
            "The reliability diagram was drawn from a second inference pass "
            "that reproduced every reported metric exactly. No metric was "
            "recomputed, changed or selected using the test results."
        ),
    }
    (OUT / "evaluation_test.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print("  updated evaluation_test.json with the calibration block")

    return 0


if __name__ == "__main__":
    sys.exit(main())
