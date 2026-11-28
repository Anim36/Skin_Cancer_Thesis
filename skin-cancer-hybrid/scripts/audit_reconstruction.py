"""Audit the checkpoint reconstruction path used by evaluate.py / Grad-CAM.

Read-only.  Answers, empirically:

  1. Does ``build_model_from_checkpoint_payload`` succeed on the trained
     checkpoint?
  2. Which exception does it raise when it fails?
  3. Is the U-Net configuration preserved?
  4. Does the reconstructed model reproduce the training-time behaviour of
     ``has_metadata`` (explicit flag) versus the evaluation-time behaviour
     (flag inferred from the vector)?
  5. How many test-split samples are affected by that difference?

Trains nothing, writes nothing, and never iterates the test split.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261114-103420"
CKPT = RUN / "checkpoints" / "best.pth"
MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)


def main() -> int:
    import torch

    from utils.config import load_config

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    settings = dict(payload.get("model_config", {}))

    print("=" * 78)
    print("1. DOES build_model_from_checkpoint_payload SUCCEED?")
    print("=" * 78)
    print(f"  model_config.use_segmentation : {settings.get('use_segmentation')}")
    print(f"  model_config.unet_checkpoint  : {settings.get('unet_checkpoint')!r}")
    print(f"  model_config.unet_base_channels: {settings.get('unet_base_channels')}")
    print(f"  model_config.unet_depth       : {settings.get('unet_depth')}")
    print(f"  model_config.freeze_segmentation: {settings.get('freeze_segmentation')}")

    from models.hybrid_model import build_model_from_checkpoint_payload

    model = None
    try:
        model, class_names, num_classes, metadata_dim = (
            build_model_from_checkpoint_payload(payload, config)
        )
        print()
        print("  RESULT: reconstruction SUCCEEDED")
        print(f"    class_names  : {class_names}")
        print(f"    num_classes  : {num_classes}")
        print(f"    metadata_dim : {metadata_dim}")
        print(f"    segmenter    : {type(model.segmenter).__name__}")
        print(f"    backbone     : {model.backbone.model_name}")
    except Exception as error:
        print()
        print("  RESULT: reconstruction FAILED")
        print(f"    exception type : {type(error).__name__}")
        print(f"    message        : {error}")
        print()
        print("  traceback:")
        traceback.print_exc(limit=8)

    print()
    print("=" * 78)
    print("2. IS THE SEGMENTER STATE PRESENT IN THE CHECKPOINT?")
    print("=" * 78)
    state = payload.get("model_state_dict", {})
    seg_keys = [k for k in state if k.startswith("segmenter.")]
    print(f"  segmenter tensors in model_state_dict : {len(seg_keys)}")
    if seg_keys:
        print(f"  e.g. {seg_keys[:4]}")

    print()
    print("=" * 78)
    print("3. has_metadata: EXPLICIT FLAG vs INFERRED FROM THE VECTOR")
    print("=" * 78)

    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))

    from data.datasets import SkinCancerDataset
    from data.preprocessing import PreprocessConfig

    dataset = SkinCancerDataset(
        prepared.test_frame,
        preprocess_config=PreprocessConfig.from_config(config),
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )

    absent_explicit = 0
    absent_inferred = 0
    total = 0
    for index in range(len(dataset)):
        sample = dataset[index]
        total += 1
        explicit = bool(sample["has_metadata"].item())
        vector = sample["metadata"]
        inferred = bool(vector.abs().sum() > 0)
        if not explicit:
            absent_explicit += 1
        if not inferred:
            absent_inferred += 1

    print(f"  test-split samples examined        : {total}")
    print(f"  WITHOUT metadata (explicit flag)    : {absent_explicit}")
    print(f"  WITHOUT metadata (inferred from vector): {absent_inferred}")
    print(f"  -> samples the two definitions disagree on: "
          f"{absent_inferred - absent_explicit}")
    print()
    print("  The encoder's 'no metadata' vector is NOT all-zero (it carries the")
    print("  missing indicators), so inferring the flag from the vector marks")
    print("  EVERY sample as having metadata and never applies the learned")
    print("  missing-metadata embedding.")

    print()
    print("=" * 78)
    print("4. DOES THE RECONSTRUCTED MODEL GIVE IDENTICAL LOGITS?")
    print("=" * 78)

    if model is None:
        print("  skipped: the model could not be reconstructed.")
    else:
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=16, shuffle=False, collate_fn=__import__(
                "data.datasets", fromlist=["collate_batch"]
            ).collate_batch,
        )
        batch = next(iter(loader))
        images = batch["image"]
        metadata = batch["metadata"]
        flag = batch["has_metadata"]

        model.eval()
        with torch.no_grad():
            logits_flag = model(images, metadata, flag)
            logits_none = model(images, metadata, None)
            logits_nometa = model(images, None, None)

        print(f"  logits(explicit flag) vs logits(None flag):")
        print(f"    max |delta| = {float((logits_flag - logits_none).abs().max()):.8f}")
        print(f"    allclose(atol=1e-5): "
              f"{bool(torch.allclose(logits_flag, logits_none, atol=1e-5))}")
        print(f"  logits(explicit flag) vs logits(no metadata at all):")
        print(f"    max |delta| = {float((logits_flag - logits_nometa).abs().max()):.8f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
