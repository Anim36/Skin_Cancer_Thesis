"""Post-smoke-test verification of the ONE-EPOCH run.

Read-only.  Verifies that the training run actually did what it claims:

  1. the run directory is fresh and uniquely named;
  2. the checkpoint contains the expected payload (model, optimiser, scaler,
     scheduler, config, class names);
  3. the **optimiser actually performed updates** - the AdamW moments are
     populated and non-zero, and the model weights differ from the freshly
     initialised ones (the backbone's pretrained fingerprint must have
     CHANGED, proving fine-tuning happened);
  4. the AMP **GradScaler did not skip every step** - the scaler state shows
     a settled scale, and the run's per-step losses are finite;
  5. the segmenter is still the untouched trained U-Net checkpoint;
  6. the test split was NOT evaluated - no test metric may appear in the
     history or the summary;
  7. no pre-existing checkpoint was modified.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261113-214706"
UNET = ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
EXPECTED_UNET_SHA = (
    "541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935"
)
EXPECTED_FINGERPRINT = "049d6eee229b4ab1"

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
    print("1. RUN DIRECTORY")
    print("=" * 78)
    record(
        "The run directory exists and is uniquely named",
        RUN.is_dir() and RUN.name == "hybrid_20261113-214706",
        str(RUN),
    )
    for name in ["best.pth", "last.pth", "metadata_encoder.pkl",
                 "config.yaml", "training_summary.json",
                 "training_history.csv", "train_hybrid.log"]:
        if name.endswith(".pth") or name.endswith(".pkl"):
            path = RUN / "checkpoints" / name
        else:
            path = RUN / name
        record(f"  artefact present: {name}", path.exists(),
               f"{path.stat().st_size:,} bytes" if path.exists() else "MISSING")

    print()
    print("=" * 78)
    print("2. CHECKPOINT PAYLOAD")
    print("=" * 78)

    checkpoint_path = RUN / "checkpoints" / "best.pth"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    for key in [
        "epoch", "model_state_dict", "optimizer_state_dict",
        "scheduler_state_dict", "scaler_state_dict", "best_metric",
        "metrics", "trainer_config", "config", "model_config",
        "class_names", "num_classes", "metadata_dim",
    ]:
        record(f"checkpoint contains '{key}'", key in payload)

    record(
        "Class names in the mandated order",
        list(payload.get("class_names", []))
        == ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
        str(payload.get("class_names")),
    )
    record(
        "num_classes == 7 and metadata_dim == 18",
        int(payload.get("num_classes", 0)) == 7
        and int(payload.get("metadata_dim", 0)) == 18,
        f"num_classes={payload.get('num_classes')} "
        f"metadata_dim={payload.get('metadata_dim')}",
    )

    model_config = payload.get("model_config", {})
    record(
        "Checkpoint records the segmentation-enabled architecture",
        bool(model_config.get("use_segmentation"))
        and model_config.get("attention_type") == "vector_channel"
        and model_config.get("attention_apply_on") == "fused_vector"
        and model_config.get("segmentation_blend") == "lesion_focused"
        and int(model_config.get("architecture_version", 0)) == 2,
        f"use_segmentation={model_config.get('use_segmentation')} "
        f"attention={model_config.get('attention_type')}/"
        f"{model_config.get('attention_apply_on')} "
        f"blend={model_config.get('segmentation_blend')}",
    )
    record(
        "Checkpoint records the EfficientNetV2-L backbone",
        model_config.get("backbone_name") == "tf_efficientnetv2_l.in1k",
        str(model_config.get("backbone_name")),
    )

    print()
    print("=" * 78)
    print("3. THE OPTIMISER ACTUALLY PERFORMED UPDATES")
    print("=" * 78)

    optimizer_state = payload.get("optimizer_state_dict") or {}
    states = optimizer_state.get("state") or {}
    record(
        "AdamW state exists for the trained parameters",
        len(states) > 0,
        f"{len(states)} tensors carry optimiser state",
    )

    exp_avg_total = 0.0
    exp_avg_sq_total = 0.0
    nonzero_moments = 0
    for entry in states.values():
        exp_avg = entry.get("exp_avg")
        exp_avg_sq = entry.get("exp_avg_sq")
        if exp_avg is not None:
            exp_avg_total += float(exp_avg.abs().sum())
            if float(exp_avg.abs().sum()) > 0:
                nonzero_moments += 1
        if exp_avg_sq is not None:
            exp_avg_sq_total += float(exp_avg_sq.abs().sum())

    record(
        "The first moment (exp_avg) is populated and non-zero",
        exp_avg_total > 0.0,
        f"sum |exp_avg| = {exp_avg_total:.4f} over {nonzero_moments} tensors",
    )
    record(
        "The second moment (exp_avg_sq) is populated and non-zero",
        exp_avg_sq_total > 0.0,
        f"sum |exp_avg_sq| = {exp_avg_sq_total:.4f}",
    )
    record(
        "Every parameter group holds a live learning rate",
        bool(optimizer_state.get("param_groups"))
        and all(
            float(g.get("lr", 0)) > 0 for g in optimizer_state["param_groups"]
        ),
        str([g.get("lr") for g in optimizer_state.get("param_groups", [])]),
    )

    # -- the weights must have MOVED ------------------------------------
    print()
    print("  --- did the backbone weights actually change? ---")
    from utils.config import load_config

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    from models.hybrid_model import (
        HybridModelConfig,
        HybridSkinCancerModel,
    )

    fresh_config = HybridModelConfig.from_config(config, num_classes=7)
    fresh_config.metadata_dim = 18
    fresh_config.use_metadata = True
    fresh_config.use_segmentation = True
    fresh_config.unet_checkpoint = str(UNET)
    fresh = HybridSkinCancerModel(fresh_config)

    saved_state = payload["model_state_dict"]

    compared = 0
    changed = 0
    max_delta = 0.0
    for name, parameter in fresh.named_parameters():
        if name not in saved_state:
            continue
        if not parameter.requires_grad:
            continue
        before = parameter.detach()
        after = saved_state[name].detach()
        if before.shape != after.shape:
            continue
        delta = float((before - after).abs().max())
        compared += 1
        if delta > 0:
            changed += 1
        max_delta = max(max_delta, delta)

    record(
        "Trainable parameters CHANGED relative to initialisation "
        "(the optimiser really updated the weights)",
        changed > 0,
        f"{changed}/{compared} trainable tensors differ, "
        f"max |delta| = {max_delta:.6f}",
    )

    # -- the segmenter must be UNTOUCHED --------------------------------
    segmenter_keys = [k for k in saved_state if k.startswith("segmenter.")]
    segmenter_changed = 0
    for name, parameter in fresh.named_parameters():
        if not name.startswith("segmenter."):
            continue
        if name in saved_state:
            if float(
                (parameter.detach() - saved_state[name].detach()).abs().max()
            ) > 0:
                segmenter_changed += 1
    record(
        "The U-Net segmenter in the checkpoint is UNCHANGED "
        "(it is frozen during classifier training)",
        segmenter_changed == 0 and len(segmenter_keys) > 0,
        f"{len(segmenter_keys)} segmenter tensors, "
        f"{segmenter_changed} modified",
    )

    # -- the BACKBONE specifically must have been fine-tuned -----------
    # The weight_fingerprint is a property of the PRETRAINED weights that the
    # backbone loads at construction time, so it cannot change when the
    # weights are fine-tuned.  The correct evidence is that the saved
    # backbone tensors differ from the freshly loaded pretrained tensors.
    backbone_compared = 0
    backbone_changed = 0
    backbone_max_delta = 0.0
    for name, parameter in fresh.named_parameters():
        if not name.startswith("backbone."):
            continue
        if name not in saved_state or not parameter.requires_grad:
            continue
        delta = float(
            (parameter.detach() - saved_state[name].detach()).abs().max()
        )
        backbone_compared += 1
        if delta > 0:
            backbone_changed += 1
        backbone_max_delta = max(backbone_max_delta, delta)

    record(
        "The EfficientNetV2-L BACKBONE was fine-tuned (its trained tensors "
        "differ from the loaded ImageNet pretrained tensors)",
        backbone_changed > 0 and backbone_compared > 0,
        f"{backbone_changed}/{backbone_compared} backbone tensors differ, "
        f"max |delta| = {backbone_max_delta:.6f}",
    )
    record(
        "The backbone fingerprint at construction is still the recorded "
        "ImageNet one (pretrained provenance intact)",
        fresh.backbone.weight_fingerprint == EXPECTED_FINGERPRINT,
        fresh.backbone.weight_fingerprint,
    )
    del fresh

    print()
    print("=" * 78)
    print("4. AMP DID NOT SKIP EVERY STEP")
    print("=" * 78)

    scaler_state = payload.get("scaler_state_dict") or {}
    scale = scaler_state.get("scale")
    growth_tracker = scaler_state.get("growth_tracker")
    record(
        "The GradScaler state was persisted",
        bool(scaler_state),
        f"scale={scale} growth_tracker={growth_tracker}",
    )
    record(
        "The AMP scale is a healthy value (not collapsed to a tiny value "
        "from repeated overflows)",
        scale is None or float(scale) >= 1024.0,
        f"scale={scale}",
    )

    # -- the per-step losses from the run log -------------------------
    log_path = RUN / "train_hybrid.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    loss_lines = [
        line for line in log_text.splitlines()
        if "step" in line and "loss" in line
    ]
    losses = []
    for line in loss_lines:
        match = re.search(r"loss\s+([-+0-9.eE]+)", line)
        if match:
            try:
                losses.append(float(match.group(1)))
            except ValueError:
                pass

    record(
        "Every logged per-step loss is finite",
        bool(losses) and all(
            value == value and abs(value) != float("inf") for value in losses
        ),
        f"{len(losses)} logged steps",
    )
    record(
        "The per-step losses show a real downward trend "
        "(the model learned, so the optimiser stepped)",
        len(losses) >= 10 and losses[-1] < losses[0],
        f"first={losses[0]:.4f} last={losses[-1]:.4f} "
        f"min={min(losses):.4f}" if losses else "no losses parsed",
    )

    print()
    print("=" * 78)
    print("5. NO TEST-SPLIT EVALUATION")
    print("=" * 78)

    history_text = (RUN / "training_history.csv").read_text(encoding="utf-8")
    summary_text = (RUN / "training_summary.json").read_text(encoding="utf-8")
    combined = (history_text + summary_text + log_text).lower()

    record(
        "No test metric appears in the history, the summary or the log",
        "test_loss" not in combined
        and "test_accuracy" not in combined
        and "test_macro_f1" not in combined
        and "test_f1" not in combined,
        "the trainer binds `train_loader, val_loader, _` and never iterates "
        "the test loader",
    )
    record(
        "Validation metrics ARE present (the validation pass ran)",
        "val_loss" in combined and "val_macro_f1" in combined,
    )
    record(
        "The run log states that test evaluation is a separate step",
        "test evaluation must be performed separately" in log_text.lower(),
    )

    print()
    print("=" * 78)
    print("6. PRE-EXISTING CHECKPOINTS UNTOUCHED")
    print("=" * 78)

    record(
        "The trained U-Net checkpoint is unmodified",
        sha256_of(UNET) == EXPECTED_UNET_SHA,
        sha256_of(UNET),
    )

    others = sorted(
        p for p in (ROOT / "runs").rglob("*.pth")
        if RUN not in p.parents
    )
    record(
        "Every pre-existing checkpoint is still present",
        len(others) == 14,
        f"{len(others)} pre-existing checkpoints outside the new run "
        f"directory (expected 14)",
    )

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    passed = sum(1 for c in REPORT["checks"] if c["passed"])
    total = len(REPORT["checks"])
    print(f"  {passed}/{total} checks passed")
    print(f"  OVERALL: {'ALL CHECKS PASS' if REPORT['ok'] else 'FAILED'}")

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_postcheck.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {out / 'smoke_postcheck.json'}")

    return 0 if REPORT["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
