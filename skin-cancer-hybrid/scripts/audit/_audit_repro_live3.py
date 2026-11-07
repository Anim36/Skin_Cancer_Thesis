"""Pin down the two reproducibility findings.

Finding 1: with the same seed, do the *model* metrics match exactly, and is the
only difference the wall-clock ``epoch_time``?

Finding 2: when a run is resumed, is the trajectory different because the
DataLoader shuffle order restarts, or because the trainer fails to restore its
RNG state?  Control: resume into a loader whose permutation generator has
already been advanced by the number of skipped epochs.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import ROOT  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from models.classifier import build_classifier_head  # noqa: E402
from models.efficientnetv2 import BackboneConfig, EfficientNetV2Backbone  # noqa: E402
from training.trainer import Trainer, TrainerConfig  # noqa: E402
from utils.seeding import get_generator, seed_everything, seed_worker  # noqa: E402

CLASSES = ["MEL", "NV", "BCC"]
MODEL_KEYS = ("epoch", "train_loss", "train_accuracy", "train_macro_f1",
              "val_loss", "val_accuracy", "val_macro_f1")


class TinyDataset(Dataset):
    def __init__(self, n: int = 16) -> None:
        generator = torch.Generator().manual_seed(11)
        self.images = torch.randn(n, 3, 64, 64, generator=generator)
        self.labels = torch.randint(0, len(CLASSES), (n,), generator=generator)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "image": self.images[index],
            "label": self.labels[index],
            "metadata": torch.zeros(0),
            "sample_id": f"s{index}",
            "dataset": "tiny",
        }


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = EfficientNetV2Backbone(
            BackboneConfig(name="tf_efficientnetv2_s", pretrained=False)
        )
        self.head = build_classifier_head(self.backbone.feature_dim, len(CLASSES))
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone, lr_head):
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "name": "backbone"},
            {"params": list(self.head.parameters()), "lr": lr_head, "name": "head"},
        ]


def make_config(run_dir: Path, epochs: int, seed: int = 42) -> TrainerConfig:
    return TrainerConfig(
        epochs=epochs, learning_rate=1e-3, backbone_lr=1e-4,
        output_dir=str(run_dir), checkpoint_dir=str(run_dir / "checkpoints"),
        tensorboard=False, csv_history=True, device="cpu",
        num_classes=len(CLASSES), class_names=list(CLASSES),
        early_stopping={"enabled": False}, seed=seed,
    )


def make_loader(seed: int, advance_epochs: int = 0) -> DataLoader:
    generator = get_generator(seed)
    loader = DataLoader(
        TinyDataset(), batch_size=4, shuffle=True,
        generator=generator, worker_init_fn=seed_worker, num_workers=0,
    )
    if advance_epochs:
        # Consume the permutations the skipped epochs would have used, so the
        # loader resumes at the same point in its cycle.
        sampler = loader.sampler
        for _ in range(advance_epochs):
            for _ in sampler:
                pass
    return loader


def run(tag: str, *, epochs: int, seed: int = 42, resume_from=None, advance: int = 0):
    seed_everything(seed, deterministic=True)
    run_dir = tmp / tag
    loader = make_loader(seed, advance)
    trainer = Trainer(
        Model(), loader, loader, nn.CrossEntropyLoss(),
        make_config(run_dir, epochs, seed), class_names=CLASSES,
    )
    trainer.fit(resume_from=resume_from)
    metrics = [
        {k: round(float(v), 8) for k, v in row.items() if k in MODEL_KEYS}
        for row in trainer.history.rows
    ]
    weights = {
        k: [round(float(x), 8) for x in v.detach().flatten()[:32].tolist()]
        for k, v in trainer.model.state_dict().items() if "head" in k
    }
    return {"metrics": metrics, "weights": weights, "run_dir": run_dir}


out: dict = {}
tmp = Path(tempfile.mkdtemp(prefix="audit_repro3_"))

# -- Finding 1 ---------------------------------------------------------------
a = run("run_a", epochs=2)
b = run("run_b", epochs=2)
out["finding_1"] = {
    "model_metrics_identical": a["metrics"] == b["metrics"],
    "weights_identical": a["weights"] == b["weights"],
    "run_a": a["metrics"],
    "run_b": b["metrics"],
}

# -- Finding 2 ---------------------------------------------------------------
two = run("run_two", epochs=2)
direct = run("run_direct", epochs=3)
plain = run("run_resume_plain", epochs=3,
            resume_from=two["run_dir"] / "checkpoints" / "last.pth")
advanced = run("run_resume_advanced", epochs=3,
               resume_from=two["run_dir"] / "checkpoints" / "last.pth", advance=2)

out["finding_2"] = {
    "uninterrupted_epoch2": direct["metrics"][-1],
    "resumed_fresh_loader_epoch2": plain["metrics"][-1],
    "resumed_advanced_loader_epoch2": advanced["metrics"][-1],
    "resumed_fresh_matches_uninterrupted": plain["metrics"] == [direct["metrics"][-1]],
    "resumed_advanced_matches_uninterrupted": advanced["metrics"] == [direct["metrics"][-1]],
    "weights_advanced_match": advanced["weights"] == direct["weights"],
    "conclusion": None,
}
if out["finding_2"]["resumed_advanced_matches_uninterrupted"]:
    out["finding_2"]["conclusion"] = (
        "The resume gap is caused by the DataLoader shuffle order restarting, "
        "not by a missing RNG restore in the trainer. The checkpoint stores the "
        "torch/numpy/python RNG states but not the loader's permutation state."
    )
elif out["finding_2"]["resumed_fresh_matches_uninterrupted"]:
    out["finding_2"]["conclusion"] = (
        "The resume reproduces the uninterrupted run exactly; the difference in "
        "the earlier probe came from the harness, not the trainer."
    )
else:
    out["finding_2"]["conclusion"] = (
        "Neither control reproduces the uninterrupted run: the resume does not "
        "restore enough state to continue the same trajectory."
    )

shutil.rmtree(tmp, ignore_errors=True)
output_path("_audit_repro_live.json").write_text(
    json.dumps(out, indent=2, default=str), encoding="utf-8"
)
print("WROTE")
