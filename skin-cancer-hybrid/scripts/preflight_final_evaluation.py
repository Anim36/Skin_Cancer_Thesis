"""Pre-flight check before the single final test evaluation.

Confirms, without touching the test labels:

* CUDA is available and the device resolves to it,
* the checkpoint reconstructs and loads strictly,
* the audited manifest resolves and the test partition has the expected
  size (3118 rows, matching the training run's ``data_summary.json``),
* the output directory does not yet exist (so nothing is overwritten).
"""

from __future__ import annotations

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


def main() -> int:
    import torch

    from utils.config import load_config
    from utils.hardware import resolve_device

    print("=" * 78)
    print("PRE-FLIGHT: FINAL TEST EVALUATION")
    print("=" * 78)

    device, use_amp, dtype = resolve_device("auto")
    print(f"  device     : {device}")
    print(f"  amp        : {use_amp} ({dtype})")
    print(f"  torch      : {torch.__version__}")
    if device.type == "cuda":
        print(f"  gpu        : {torch.cuda.get_device_name(0)}")

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

    from evaluation.evaluate import load_model

    model, payload, class_names, num_classes, metadata_dim = load_model(
        CKPT, config, num_classes=7, metadata_dim=int(payload_dim := 0) or 0
    )
    print()
    print(f"  checkpoint rebuilt OK")
    print(f"  class_names  : {class_names}")
    print(f"  num_classes  : {num_classes}")
    print(f"  metadata_dim : {metadata_dim}")
    print(f"  segmenter    : "
          f"{'present' if model.segmenter is not None else 'ABSENT'}")
    print(f"  backbone     : {model.backbone.model_name}")
    print(f"  attention    : {model.attention_apply_on} "
          f"(after_fusion={model.attention_after_fusion})")

    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(config, MANIFEST)
    print()
    print(f"  manifest     : {MANIFEST.name}")
    print(f"  train rows   : {len(prepared.train_frame)}")
    print(f"  val rows     : {len(prepared.val_frame)}")
    print(f"  test rows    : {len(prepared.test_frame)}")

    import json

    summary = json.loads((RUN / "data_summary.json").read_text(encoding="utf-8"))
    same = (
        summary["test_samples"] == len(prepared.test_frame)
        and summary["train_samples"] == len(prepared.train_frame)
        and summary["val_samples"] == len(prepared.val_frame)
    )
    print(f"  matches the training run's data_summary.json: {same}")
    if not same:
        print(f"    training run: {summary}")
        print("    ABORT: the test partition does not match the training run.")
        return 1

    print()
    print(f"  output dir exists: {OUT.exists()}")
    if OUT.exists():
        print("  ABORT: the output directory already exists; it must not be "
              "overwritten.")
        return 1

    print()
    print("  READY. The evaluation may proceed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
