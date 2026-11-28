"""Read-only inspection of the trained checkpoint payload.

Reports exactly what the checkpoint stores, so the evaluation and Grad-CAM
code can be audited against the real artefact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

CKPT = ROOT / "runs" / "hybrid_20261114-103420" / "checkpoints" / "best.pth"


def main() -> int:
    import torch

    payload = torch.load(CKPT, map_location="cpu", weights_only=False)

    print("=" * 78)
    print("CHECKPOINT TOP-LEVEL KEYS")
    print("=" * 78)
    for key in sorted(payload.keys()):
        value = payload[key]
        if isinstance(value, dict):
            print(f"  {key:28s} dict[{len(value)}]")
        elif isinstance(value, (list, tuple)):
            print(f"  {key:28s} {type(value).__name__}[{len(value)}] = {list(value)[:10]}")
        else:
            print(f"  {key:28s} {type(value).__name__} = {value}")

    print()
    print("=" * 78)
    print("model_config")
    print("=" * 78)
    print(json.dumps(payload.get("model_config", {}), indent=2, default=str))

    print()
    print("=" * 78)
    print("METRICS")
    print("=" * 78)
    print(json.dumps(payload.get("metrics", {}), indent=2, default=str))

    print()
    print("=" * 78)
    print("trainer_config (selected)")
    print("=" * 78)
    trainer = payload.get("trainer_config", {})
    for key in [
        "epochs", "batch_size", "gradient_accumulation_steps", "amp",
        "device", "num_classes", "metadata_dim", "learning_rate",
        "monitor", "save_best", "save_last",
    ]:
        if key in trainer:
            print(f"  {key:32s}: {trainer[key]}")

    print()
    print("=" * 78)
    print("model_state_dict: segmentation / metadata tensors")
    print("=" * 78)
    state = payload.get("model_state_dict", {})
    seg = [k for k in state if "segment" in k.lower()]
    meta = [k for k in state if "metadata_encoder" in k]
    print(f"  segmenter tensors   : {len(seg)}")
    print(f"  metadata-enc tensors: {len(meta)}")
    backbone = [k for k in state if k.startswith("backbone.")]
    print(f"  backbone tensors    : {len(backbone)}")
    print(f"  total tensors       : {len(state)}")

    print()
    print("=" * 78)
    print("config (project config stored in the checkpoint)")
    print("=" * 78)
    project_config = payload.get("config", {})
    for path in [
        "preprocessing.denoise",
        "preprocessing.hair_removal",
        "preprocessing.clahe",
        "preprocessing.image_size",
        "hybrid.use_segmentation",
        "hybrid.unet_checkpoint",
        "hybrid.segmentation_blend",
        "hybrid.architecture_version",
        "attention.type",
        "attention.apply_on",
        "backbone.name",
        "backbone.pretrained",
        "metadata_encoder.output_dim",
        "training.batch_size",
        "training.gradient_accumulation_steps",
        "training.amp",
        "training.epochs",
    ]:
        node = project_config
        for part in path.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                node = "<absent>"
                break
        print(f"  {path:42s}: {node}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
