"""Train the EfficientNetV2 baseline (ablation experiment A).

Usage
-----
::

    python training/train_baseline.py --data-dir data/raw
    python training/train_baseline.py --set training.loss=weighted_ce
    python training/train_baseline.py --set training.loss=ce

This script trains **only the backbone + classification head**:
no attention, no metadata fusion, no segmentation.  It is the reference point
against which every other component is measured in the ablation study.

Because the baseline is the same architecture without the extra blocks, the
comparison is controlled: the same split, the same preprocessing, the same
optimizer and the same schedule are used.

Loss comparison
---------------
``--set training.loss=ce`` / ``weighted_ce`` / ``weighted_focal`` allows the
three loss functions to be compared on an identical split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pipeline import build_dataloaders, prepare_data
from data.pipeline import prepare_data_from_audited_manifest
from models.classifier import build_classifier_head
from models.efficientnetv2 import BackboneConfig, EfficientNetV2Backbone
from models.losses import build_loss
from training.cli_utils import build_config_from_args, make_run_directory, parse_args, print_banner
from training.trainer import Trainer, TrainerConfig
from training.train_hybrid import build_trainer_config
from utils.logging_utils import setup_logging
from utils.seeding import seed_everything


class BaselineModel(torch.nn.Module):
    """EfficientNetV2 feature extractor + linear/MLP classification head."""

    def __init__(self, config, num_classes: int) -> None:
        super().__init__()
        backbone_config = BackboneConfig.from_config(config)
        self.backbone = EfficientNetV2Backbone(backbone_config)
        self.head = build_classifier_head(
            in_dim=self.backbone.feature_dim,
            num_classes=num_classes,
            config=config,
        )
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        features = self.backbone.forward_features(images)
        return self.head(features)

    def parameter_groups(self, lr_backbone: float, lr_head: float):
        groups = self.backbone.parameter_groups(lr_backbone, lr_head)
        head_parameters = [p for p in self.head.parameters() if p.requires_grad]
        if head_parameters:
            groups.append({"params": head_parameters, "lr": lr_head, "name": "head"})
        return groups

    def to_config_dict(self) -> dict:
        """Serialise the architecture so a checkpoint can rebuild it exactly.

        The baseline model is not a :class:`HybridSkinCancerModel`, so its
        architecture is described explicitly.
        """
        return {
            "kind": "baseline",
            "backbone_name": self.backbone.config.name,
            "feature_dim": self.backbone.feature_dim,
            "num_classes": self.head.num_classes,
            "head_dims": [layer.out_features for layer in self.head.hidden
                          if isinstance(layer, torch.nn.Linear)],
            "head_dropout": self.head.hidden[-1].p
            if isinstance(self.head.hidden[-1], torch.nn.Dropout) else 0.0,
            "metadata_dim": 0,
        }


def main() -> int:
    print_banner("EfficientNetV2 baseline training (ablation A)")
    args = parse_args(
        "Train the EfficientNetV2 baseline classifier.",
        extra_arguments=[
            (
                ["--audited-manifest"],
                {
                    "type": str,
                    "default": None,
                    "help": "Path to the audited master manifest that already "
                    "contains the leakage-safe train/validation/test split "
                    "(e.g. reports/dataset_inspection/"
                    "master_dataset_manifest_split.csv). When given, the "
                    "audited split is used verbatim - the raw dataset loaders "
                    "are not called and no new split is generated.",
                },
            )
        ],
    )
    config = build_config_from_args(args)

    run_dir = make_run_directory(config, "baseline")
    logger = setup_logging("skin-cancer-hybrid", run_dir, filename="train_baseline.log")
    logger.info("run directory | %s", run_dir)

    seed = int(config.get("project.seed", 42))
    seed_everything(seed, deterministic=bool(config.get("project.deterministic", True)))

    if args.audited_manifest:
        # The audited manifest already carries a leakage-safe split.  It is
        # used verbatim: no harmonisation, no deduplication, no re-splitting
        # and no raw dataset loader is involved.
        prepared = prepare_data_from_audited_manifest(
            config,
            args.audited_manifest,
        )
    else:
        prepared = prepare_data(
            config,
            datasets=args.datasets,
            raw_dir=args.data_dir,
            include_scc=args.include_scc,
        )
    for message in prepared.warnings:
        logger.warning("%s", message)
    logger.info(
        "data ready | train=%d val=%d | classes=%s",
        len(prepared.train_frame),
        len(prepared.val_frame),
        prepared.class_names,
    )

    if args.audited_manifest:
        logger.info("audited manifest: %s", Path(args.audited_manifest).resolve())
    logger.info(
        "split sizes | train=%d validation=%d test=%d | total=%d",
        len(prepared.train_frame),
        len(prepared.val_frame),
        len(prepared.test_frame),
        len(prepared.manifest),
    )
    logger.info("class names (head order): %s", prepared.class_names)

    for split_name, frame in (
        ("train", prepared.train_frame),
        ("validation", prepared.val_frame),
        ("test", prepared.test_frame),
    ):
        class_counts = (
            frame["unified_label"].value_counts().to_dict()
            if "unified_label" in frame.columns
            else {}
        )
        dataset_counts = (
            frame["dataset"].value_counts().to_dict()
            if "dataset" in frame.columns
            else {}
        )
        logger.info(
            "%s | n=%d | classes=%s | datasets=%s",
            split_name,
            len(frame),
            class_counts,
            dataset_counts,
        )

    if prepared.class_weights is not None:
        weights = prepared.class_weights.detach().cpu().tolist()
        logger.info(
            "class weights (train split only): %s",
            {
                name: round(float(weight), 6)
                for name, weight in zip(prepared.class_names, weights)
            },
        )

    if len(prepared.train_frame) == 0:
        logger.error("The training split is empty.")
        return 1

    train_loader, val_loader, _ = build_dataloaders(prepared, config)

    model = BaselineModel(config, prepared.num_classes)
    logger.info(
        "baseline model ready | params=%s",
        f"{sum(p.numel() for p in model.parameters()):,}",
    )
    # Record the provenance of the backbone weights so the log states plainly
    # whether this run used the ImageNet initialisation or random weights.
    logger.info(
        "backbone | name=%s | pretrained=%s | source=%s | fingerprint=%s",
        model.backbone.model_name,
        model.backbone.pretrained,
        model.backbone.pretrained_source or "none",
        model.backbone.weight_fingerprint,
    )
    if not model.backbone.pretrained:
        logger.warning(
            "The backbone is NOT pretrained (backbone.pretrained=false). This "
            "is a from-scratch control run, not a transfer-learning baseline."
        )

    training = config.get("training", {}) or {}
    focal = training.get("focal", {}) or {}
    criterion = build_loss(
        name=str(training.get("loss", "weighted_focal")),
        num_classes=prepared.num_classes,
        class_weights=prepared.class_weights,
        gamma=float(focal.get("gamma", 2.0)),
        alpha=focal.get("alpha", None),
        label_smoothing=float(focal.get("label_smoothing", 0.0)),
    )

    trainer_config = build_trainer_config(config, run_dir, args)
    trainer_config.num_classes = prepared.num_classes
    trainer_config.class_names = prepared.class_names

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=trainer_config,
        metadata_dim=0,
        class_names=prepared.class_names,
        project_config=config,
        model_config=model.to_config_dict(),
    )

    summary = trainer.fit(resume_from=args.resume)
    logger.info("baseline training finished | best metric %.4f", summary["best_metric"])

    with (run_dir / "data_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(prepared.summary(), handle, indent=2, default=str)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
