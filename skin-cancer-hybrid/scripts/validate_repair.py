"""Validate the proposed repair against the real checkpoint.

Read-only.  Confirms:

  1. The segmenter weights embedded in the classifier checkpoint are
     bit-identical to the trained U-Net checkpoint on disk.
  2. Rebuilding the model with the segmenter taken from the checkpoint's own
     ``segmenter.*`` tensors produces a working model.
  3. The explicit ``has_metadata`` flag and the encoder's vector-inferred
     fallback agree on every validation and test sample (the fallback uses
     ``abs().sum() > 0``, not a signed sum).
  4. The reconstructed model produces finite logits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261114-103420"
CKPT = RUN / "checkpoints" / "best.pth"
UNET_CKPT = ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
MANIFEST = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)

OK: dict = {}


def main() -> int:
    import numpy as np
    import torch

    from utils.config import load_config

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    settings = dict(payload["model_config"])

    # -- 1. embedded segmenter vs the on-disk U-Net --------------------
    print("=" * 78)
    print("1. EMBEDDED SEGMENTER vs THE TRAINED U-NET FILE")
    print("=" * 78)

    embedded = {
        key[len("segmenter."):]: value
        for key, value in state.items()
        if key.startswith("segmenter.")
    }
    unet_payload = torch.load(UNET_CKPT, map_location="cpu", weights_only=False)
    unet_state = unet_payload.get(
        "model_state_dict", unet_payload.get("state_dict", unet_payload)
    )
    print(f"  embedded tensors: {len(embedded)}   on-disk tensors: {len(unet_state)}")
    print(f"  same key set: {set(embedded) == set(unet_state)}")

    max_delta = 0.0
    identical = True
    for key in unet_state:
        if key not in embedded:
            identical = False
            continue
        a = unet_state[key].float()
        b = embedded[key].float()
        if a.shape != b.shape:
            identical = False
            continue
        max_delta = max(max_delta, float((a - b).abs().max()))
    print(f"  max |delta| over all shared keys: {max_delta}")
    print(f"  bit-identical: {identical and max_delta == 0.0}")
    OK["segmenter_bit_identical"] = bool(identical and max_delta == 0.0)

    # -- 2. rebuild the model from the checkpoint alone ----------------
    print()
    print("=" * 78)
    print("2. REBUILD THE MODEL WITH THE SEGMENTER FROM THE CHECKPOINT")
    print("=" * 78)

    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )

    model_config = HybridModelConfig(**settings)
    print(f"  saved use_segmentation : {model_config.use_segmentation}")
    print(f"  saved unet_checkpoint  : {model_config.unet_checkpoint!r}")
    print(f"  saved unet_base_channels: {model_config.unet_base_channels}")
    print(f"  saved unet_depth       : {model_config.unet_depth}")
    print(f"  saved backbone_name    : {model_config.backbone_name}")
    print(f"  saved architecture_version: {model_config.architecture_version}")

    # The proposed repair: build the U-Net geometry and let the checkpoint's
    # own strict state-dict load fill in the weights.
    model_config.segmenter_from_state_dict = True
    model = HybridSkinCancerModel(model_config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    print("  model rebuilt and loaded with strict=True")
    print(f"  segmenter: {type(model.segmenter).__name__}")
    OK["rebuild_from_checkpoint"] = True

    # The segmenter must equal the on-disk U-Net after the load.
    live = model.segmenter.state_dict()
    delta = max(
        float((live[key].float() - unet_state[key].float()).abs().max())
        for key in unet_state
    )
    print(f"  live segmenter vs on-disk U-Net max |delta|: {delta}")
    OK["live_segmenter_matches_unet"] = delta == 0.0

    # -- 3. has_metadata semantics -------------------------------------
    print()
    print("=" * 78)
    print("3. has_metadata: EXPLICIT FLAG vs THE ENCODER'S FALLBACK")
    print("=" * 78)

    from data.pipeline import prepare_data_from_audited_manifest
    from data.metadata_join import record_has_metadata

    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))

    for split_name in ("val", "test"):
        frame = {"val": prepared.val_frame, "test": prepared.test_frame}[split_name]
        records = [
            json.loads(raw) if isinstance(raw, str) and raw else {}
            for raw in frame["metadata"].tolist()
        ]
        vectors = prepared.metadata_encoder.transform_batch(records)
        explicit = np.array(
            [record_has_metadata(r) for r in records], dtype=bool
        )
        # The fallback the encoder actually uses when has_metadata is None.
        inferred = np.abs(vectors).sum(axis=1) > 0
        disagree = int((explicit != inferred).sum())
        print(f"  {split_name}: n={len(records)}  "
              f"explicit_absent={int((~explicit).sum())}  "
              f"inferred_absent={int((~inferred).sum())}  "
              f"DISAGREEMENTS={disagree}")
        OK[f"has_metadata_disagreements_{split_name}"] = disagree

    # -- 4. logits ------------------------------------------------------
    print()
    print("=" * 78)
    print("4. LOGITS: EXPLICIT FLAG vs None FLAG")
    print("=" * 78)

    from data.datasets import SkinCancerDataset, collate_batch
    from data.preprocessing import PreprocessConfig

    dataset = SkinCancerDataset(
        prepared.test_frame.head(64),
        preprocess_config=PreprocessConfig.from_config(config),
        train=False,
        metadata_encoder=prepared.metadata_encoder,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=16, shuffle=False, collate_fn=collate_batch
    )
    batch = next(iter(loader))
    images = batch["image"]
    metadata = batch["metadata"]
    flag = batch["has_metadata"]

    with torch.no_grad():
        logits_flag = model(images, metadata, flag)
        logits_none = model(images, metadata, None)

    print(f"  logits finite (explicit flag): {bool(torch.isfinite(logits_flag).all())}")
    print(f"  logits finite (None flag)     : {bool(torch.isfinite(logits_none).all())}")
    delta = float((logits_flag - logits_none).abs().max())
    print(f"  max |delta| between the two calls: {delta}")
    print(f"  identical predictions: "
          f"{bool((logits_flag.argmax(1) == logits_none.argmax(1)).all())}")
    OK["logits_finite"] = bool(torch.isfinite(logits_flag).all())
    OK["logit_delta_flag_vs_none"] = delta

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(json.dumps(OK, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
