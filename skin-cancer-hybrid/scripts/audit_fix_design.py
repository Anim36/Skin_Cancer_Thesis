"""Verify the proposed fixes against the real artefacts.

Read-only.  Answers four questions that decide how the evaluation must be
repaired:

  1. Can the frozen U-Net be rebuilt from the *classifier* checkpoint's own
     ``segmenter.*`` tensors (the external U-Net file path was stripped from
     the stored configuration)?
  2. Are those embedded weights numerically identical to the trained U-Net
     checkpoint on disk?
  3. Is the metadata encoder refitted from the audited manifest identical to
     the saved ``metadata_encoder.pkl``?
  4. Do the explicit ``has_metadata`` flag and the vector-inferred flag agree
     on the validation and test splits?

Nothing here touches the test split's *labels* for model selection; it only
inspects metadata plumbing.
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

RESULTS: dict = {}


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main() -> int:
    import torch

    from utils.config import load_config

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

    # ------------------------------------------------------------------
    section("1/2. EMBEDDED SEGMENTER WEIGHTS vs THE TRAINED U-NET FILE")
    # ------------------------------------------------------------------
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    settings = dict(payload["model_config"])

    embedded = {
        key[len("segmenter."):]: value
        for key, value in state.items()
        if key.startswith("segmenter.")
    }
    print(f"  embedded segmenter tensors: {len(embedded)}")

    from models.unet import UNet

    unet = UNet(
        in_channels=int(settings.get("in_channels", 3)),
        out_channels=1,
        base_channels=int(settings.get("unet_base_channels", 32)),
        depth=int(settings.get("unet_depth", 4)),
    )
    missing, unexpected = unet.load_state_dict(embedded, strict=False)
    print(f"  strict load -> missing={list(missing)} unexpected={list(unexpected)}")
    RESULTS["unet_state_dict_matches"] = not missing and not unexpected

    # Compare against the trained U-Net checkpoint on disk.
    unet_payload = torch.load(UNET_CKPT, map_location="cpu", weights_only=False)
    unet_state = unet_payload.get(
        "model_state_dict", unet_payload.get("state_dict", unet_payload)
    )
    print(f"  on-disk U-Net tensors      : {len(unet_state)}")

    shared = sorted(set(unet_state) & set(embedded))
    only_disk = sorted(set(unet_state) - set(embedded))
    only_embed = sorted(set(embedded) - set(unet_state))
    print(f"  shared keys                : {len(shared)}")
    print(f"  only on disk               : {only_disk}")
    print(f"  only embedded              : {only_embed}")

    max_delta = 0.0
    for key in shared:
        a = unet_state[key].float()
        b = embedded[key].float()
        if a.shape != b.shape:
            print(f"    SHAPE MISMATCH {key}: {tuple(a.shape)} vs {tuple(b.shape)}")
            max_delta = float("inf")
            break
        max_delta = max(max_delta, float((a - b).abs().max()))
    print(f"  max |delta| over shared keys: {max_delta}")
    RESULTS["segmenter_weights_identical"] = max_delta == 0.0
    RESULTS["unet_key_set_identical"] = not only_disk and not only_embed

    # ------------------------------------------------------------------
    section("3. METADATA ENCODER: REFIT vs SAVED metadata_encoder.pkl")
    # ------------------------------------------------------------------
    from data.metadata import MetadataEncoder
    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(config, str(MANIFEST))
    refit = prepared.metadata_encoder

    saved = MetadataEncoder.load(RUN / "checkpoints" / "metadata_encoder.pkl")

    print(f"  refit output_dim : {refit.output_dim}")
    print(f"  saved output_dim : {saved.output_dim}")
    RESULTS["metadata_dim_match"] = refit.output_dim == saved.output_dim

    print(f"  refit medians == saved medians : "
          f"{refit.numerical_medians == saved.numerical_medians}")
    print(f"  refit means   == saved means   : "
          f"{refit.numerical_means == saved.numerical_means}")
    print(f"  refit stds    == saved stds    : "
          f"{refit.numerical_stds == saved.numerical_stds}")
    print(f"  refit vocabs  == saved vocabs  : "
          f"{refit.categorical_vocabularies == saved.categorical_vocabularies}")
    RESULTS["metadata_encoder_identical"] = (
        refit.numerical_medians == saved.numerical_medians
        and refit.numerical_means == saved.numerical_means
        and refit.numerical_stds == saved.numerical_stds
        and refit.categorical_vocabularies == saved.categorical_vocabularies
    )

    # Transform equality on every validation and test record.
    import json as _json

    for split_name in ("val", "test"):
        frame = {"val": prepared.val_frame, "test": prepared.test_frame}[split_name]
        records = [
            _json.loads(raw) if isinstance(raw, str) and raw else {}
            for raw in frame["metadata"].tolist()
        ]
        a = refit.transform_batch(records)
        b = saved.transform_batch(records)
        delta = float(abs(a - b).max())
        print(f"  {split_name}: {len(records)} records, "
              f"max |delta| between refit and saved = {delta:.10f}")
        RESULTS[f"metadata_transform_delta_{split_name}"] = delta

    # ------------------------------------------------------------------
    section("4. has_metadata: EXPLICIT FLAG vs VECTOR-INFERRED FLAG")
    # ------------------------------------------------------------------
    from data.metadata_join import record_has_metadata

    for split_name in ("val", "test"):
        frame = {"val": prepared.val_frame, "test": prepared.test_frame}[split_name]
        records = [
            _json.loads(raw) if isinstance(raw, str) and raw else {}
            for raw in frame["metadata"].tolist()
        ]
        explicit = [record_has_metadata(r) for r in records]
        vectors = refit.transform_batch(records)
        inferred = [bool(v.sum() > 0) for v in vectors]
        disagree = sum(1 for e, i in zip(explicit, inferred) if e != i)
        print(f"  {split_name}: n={len(records)}  "
              f"explicit_absent={explicit.count(False)}  "
              f"inferred_absent={inferred.count(False)}  "
              f"disagreements={disagree}")
        RESULTS[f"has_metadata_disagreements_{split_name}"] = disagree

    # ------------------------------------------------------------------
    section("5. CONFIG EQUIVALENCE (training run vs configs/default.yaml)")
    # ------------------------------------------------------------------
    stored = payload.get("config", {})
    for key in ("preprocessing.denoise", "preprocessing.hair_removal",
                "preprocessing.clahe", "preprocessing.image_size",
                "preprocessing.denoise_strength"):
        node = stored
        for part in key.split("."):
            node = node.get(part, "<absent>") if isinstance(node, dict) else "<absent>"
        live = config.get(key, "<absent>")
        same = node == live
        print(f"  {key:36s} stored={node!r:<12} live={live!r:<12} "
              f"{'OK' if same else 'DIFFERENT'}")
        RESULTS[f"config_{key}"] = same

    print()
    print(f"  stored hybrid.unet_checkpoint = "
          f"{stored.get('hybrid', {}).get('unet_checkpoint')!r}")
    print(f"  stored hybrid.use_segmentation = "
          f"{stored.get('hybrid', {}).get('use_segmentation')!r}")
    print(f"  model_config.unet_checkpoint   = "
          f"{settings.get('unet_checkpoint')!r}")
    print(f"  model_config.use_segmentation  = "
          f"{settings.get('use_segmentation')!r}")

    section("SUMMARY")
    print(json.dumps(RESULTS, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
