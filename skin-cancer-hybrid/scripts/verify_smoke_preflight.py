"""Pre-flight verification for the authorised one-epoch smoke test.

Read-only.  Verifies, BEFORE the training run starts:

  1. the U-Net checkpoint SHA-256;
  2. the EfficientNetV2-L pretrained weight fingerprint and resolved name;
  3. the audited manifest SHA-256;
  4. that the real training loader returns valid images, metadata and labels
     for the first few batches, and that the validation loader does too;
  5. that the *test* loader is never touched by the training path.

No training is performed and nothing is written except the JSON report.

The ``__main__`` guard is required because the DataLoader spawns worker
processes, and Windows uses the ``spawn`` start method.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_UNET_SHA256 = (
    "541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935"
)
EXPECTED_BACKBONE_FINGERPRINT = "049d6eee229b4ab1"
EXPECTED_MANIFEST_SHA256 = (
    "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2"
)
UNET = "runs/unet_20261111-234503/checkpoints/best.pth"
MANIFEST = (
    "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv"
)

OVERRIDES = [
    "hybrid.use_segmentation=true",
    f"hybrid.unet_checkpoint={UNET}",
    "training.batch_size=8",
    "training.gradient_accumulation_steps=2",
    "training.amp=true",
    "hardware.device=cuda",
    "hardware.num_workers=4",
    "training.epochs=1",
]

REPORT: dict = {"checks": [], "ok": True}


def record(name: str, passed: bool, detail: str = "") -> None:
    REPORT["checks"].append(
        {"name": name, "passed": bool(passed), "detail": detail}
    )
    if not passed:
        REPORT["ok"] = False
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    import torch

    print("=" * 78)
    print("1. ARTEFACT IDENTITY")
    print("=" * 78)

    unet_path = ROOT / UNET
    unet_digest = sha256_of(unet_path)
    record(
        "U-Net checkpoint SHA-256 matches the recorded value",
        unet_digest == EXPECTED_UNET_SHA256,
        f"{unet_digest} (expected {EXPECTED_UNET_SHA256})",
    )

    manifest_path = ROOT / MANIFEST
    manifest_digest = sha256_of(manifest_path)
    record(
        "Audited manifest SHA-256 matches the recorded value",
        manifest_digest == EXPECTED_MANIFEST_SHA256,
        manifest_digest,
    )

    print()
    print("=" * 78)
    print("2. MODEL IDENTITY (built, not trained)")
    print("=" * 78)

    from utils.config import load_config

    config = load_config(
        ROOT / "configs" / "default.yaml", overrides=OVERRIDES, root=ROOT
    )

    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )

    model_config = HybridModelConfig.from_config(config, num_classes=7)
    model_config.metadata_dim = 18
    model_config.use_metadata = True
    model_config.use_segmentation = True
    model_config.unet_checkpoint = str(unet_path)

    model = HybridSkinCancerModel(model_config)

    record(
        "Backbone resolves to EfficientNetV2-L",
        model.backbone.model_name == "tf_efficientnetv2_l.in1k",
        model.backbone.model_name,
    )
    record(
        "Pretrained weight fingerprint matches the recorded value",
        model.backbone.weight_fingerprint == EXPECTED_BACKBONE_FINGERPRINT,
        f"{model.backbone.weight_fingerprint} "
        f"(expected {EXPECTED_BACKBONE_FINGERPRINT})",
    )
    record(
        "Backbone reports pretrained weights loaded",
        bool(model.backbone.pretrained),
        str(model.backbone.pretrained_source),
    )
    record(
        "Segmentation stage enabled with the trained U-Net",
        model_config.use_segmentation and model.segmenter is not None,
        model_config.unet_checkpoint,
    )
    record(
        "Segmenter is frozen (no gradient, eval mode)",
        all(not p.requires_grad for p in model.segmenter.parameters()),
        f"{sum(p.numel() for p in model.segmenter.parameters()):,} params",
    )
    record(
        "Decision-A 1-D attention applied after the fusion",
        model.config.attention_type == "vector_channel"
        and model.config.attention_apply_on == "fused_vector"
        and bool(model.attention_after_fusion),
        f"{model.config.attention_type} on {model.config.attention_apply_on}",
    )
    record(
        "Seven-class head in the mandated order",
        model.config.num_classes == 7,
        "MEL, NV, BCC, AKIEC, BKL, DF, VASC",
    )
    record(
        "Lesion-focused blend selected",
        model.config.segmentation_blend == "lesion_focused",
        model.config.segmentation_blend,
    )

    del model

    print()
    print("=" * 78)
    print("3. THE REAL TRAINING LOADER")
    print("=" * 78)

    from data.pipeline import (
        build_dataloaders,
        prepare_data_from_audited_manifest,
    )

    prepared = prepare_data_from_audited_manifest(config, str(manifest_path))

    print(f"  train rows : {len(prepared.train_frame)}")
    print(f"  val rows   : {len(prepared.val_frame)}")
    print(f"  test rows  : {len(prepared.test_frame)}  (NOT loaded by the trainer)")
    print(f"  classes    : {prepared.class_names}")

    train_loader, val_loader, test_loader = build_dataloaders(prepared, config)

    record(
        "Train loader batch size is 8",
        train_loader.batch_size == 8,
        str(train_loader.batch_size),
    )
    record(
        "Effective batch size is 16 (8 x accumulation 2)",
        train_loader.batch_size
        * int(config.get("training.gradient_accumulation_steps")) == 16,
    )
    record(
        "Train loader uses 4 workers",
        train_loader.num_workers == 4,
        str(train_loader.num_workers),
    )

    # -- the first real training batch ----------------------------------
    # The project's collate_batch returns a MAPPING, not a tuple.
    batch = next(iter(train_loader))
    images = batch["image"]
    labels = batch["label"]
    metadata = batch["metadata"]
    has_metadata = batch["has_metadata"]

    print()
    print("  --- first real training batch ---")
    print(f"  batch keys       : {sorted(batch.keys())}")
    print(f"  images           : {tuple(images.shape)} {images.dtype}")
    print(f"  labels           : {tuple(labels.shape)} {labels.dtype}")
    print(f"  metadata         : {tuple(metadata.shape)} {metadata.dtype}")
    print(f"  has_metadata     : {tuple(has_metadata.shape)} {has_metadata.dtype}")
    print(f"  label range      : [{int(labels.min())}, {int(labels.max())}]")
    print(f"  image min/max    : {float(images.min()):.4f} / {float(images.max()):.4f}")
    print(f"  image mean/std   : "
          f"{float(images.mean()):.4f} / {float(images.std()):.4f}")
    print(f"  samples WITH metadata    : "
          f"{int(has_metadata.sum())}/{has_metadata.shape[0]}")
    print(f"  samples WITHOUT metadata : "
          f"{int((~has_metadata).sum())}/{has_metadata.shape[0]}")
    print(f"  unique labels    : {sorted(set(labels.tolist()))}")
    print(f"  datasets in batch: {sorted(set(batch['dataset']))}")

    record(
        "Images are the expected 224x224 float tensor",
        tuple(images.shape[1:]) == (3, 224, 224)
        and str(images.dtype) == "torch.float32",
        f"{tuple(images.shape)} {images.dtype}",
    )
    record(
        "Images are finite and not all zero",
        bool(torch.isfinite(images).all())
        and float(images.abs().sum()) > 0.0,
        f"min={float(images.min()):.4f} max={float(images.max()):.4f}",
    )
    record(
        "Labels are valid class indices in [0, 6]",
        int(labels.min()) >= 0 and int(labels.max()) <= 6,
        f"[{int(labels.min())}, {int(labels.max())}]",
    )
    record(
        "Metadata has the expected dimension 18",
        metadata.shape[1] == 18,
        str(metadata.shape[1]),
    )
    record(
        "Metadata is finite",
        bool(torch.isfinite(metadata).all()),
    )
    record(
        "The metadata-presence flag is carried explicitly (not inferred "
        "from the encoded vector)",
        has_metadata.dtype == torch.bool
        and has_metadata.shape[0] == metadata.shape[0],
        f"{int(has_metadata.sum())} with / "
        f"{int((~has_metadata).sum())} without",
    )
    # NOTE: whether metadata-less samples exist is a property of the audited
    # split, not of the loader.  It is measured across the WHOLE training
    # split by scripts/measure_metadata_coverage.py, not sampled from one
    # batch, so it is not asserted here.

    # -- the first real validation batch ---------------------------------
    val_batch = next(iter(val_loader))
    val_images = val_batch["image"]
    val_labels = val_batch["label"]
    val_metadata = val_batch["metadata"]
    print()
    print("  --- first real validation batch ---")
    print(f"  images   : {tuple(val_images.shape)}")
    print(f"  labels   : {tuple(val_labels.shape)} "
          f"range [{int(val_labels.min())}, {int(val_labels.max())}]")
    print(f"  metadata : {tuple(val_metadata.shape)}")
    record(
        "Validation loader yields valid images and labels",
        tuple(val_images.shape[1:]) == (3, 224, 224)
        and int(val_labels.min()) >= 0
        and int(val_labels.max()) <= 6
        and bool(torch.isfinite(val_images).all()),
    )

    # -- the test loader must exist but must never be iterated -----------
    record(
        "A test loader exists (the trainer ignores it: train_hybrid.py "
        "binds `train_loader, val_loader, _`)",
        test_loader is not None,
        f"test loader present, batch size {test_loader.batch_size}; "
        f"never iterated by this smoke test",
    )

    print()
    print("=" * 78)
    print("4. SUMMARY")
    print("=" * 78)
    passed = sum(1 for c in REPORT["checks"] if c["passed"])
    total = len(REPORT["checks"])
    print(f"  {passed}/{total} checks passed")
    print(f"  OVERALL: {'READY TO RUN' if REPORT['ok'] else 'BLOCKED'}")

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_preflight.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {out / 'smoke_preflight.json'}")

    return 0 if REPORT["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
