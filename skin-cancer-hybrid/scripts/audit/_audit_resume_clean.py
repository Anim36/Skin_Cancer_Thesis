"""Clean, non-perturbing test of resume reproducibility.

The earlier probes were invalid: iterating ``loader.sampler`` to read the
permutation *consumes* a draw from the loader's generator, so the recorded
order was not the order the trainer actually trained on.  Here the order is
captured from the samples themselves (the dataset records the index it
returns), which perturbs nothing.

Runs (all seed 42, epochs=3, scheduler="none"):

  A  uninterrupted 3 epochs,
  B  crash after epoch 0, then plain resume,
  C  crash after epoch 0, then resume with the loader generator advanced by
     exactly one epoch (two generator draws: the base seed and the
     permutation).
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
KEYS = ("epoch", "train_loss", "train_accuracy", "train_macro_f1",
        "val_loss", "val_accuracy", "val_macro_f1")

ORDER: list[int] = []


class RecordingDataset(Dataset):
    """Records the index of every sample it hands out - no RNG involved."""

    def __init__(self, n: int = 16) -> None:
        generator = torch.Generator().manual_seed(11)
        self.images = torch.randn(n, 3, 64, 64, generator=generator)
        self.labels = torch.randint(0, len(CLASSES), (n,), generator=generator)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        ORDER.append(int(index))
        return {"image": self.images[index], "label": self.labels[index],
                "metadata": torch.zeros(0), "sample_id": f"s{index}", "dataset": "tiny"}


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = EfficientNetV2Backbone(
            BackboneConfig(name="tf_efficientnetv2_s", pretrained=False))
        self.head = build_classifier_head(self.backbone.feature_dim, len(CLASSES))
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone, lr_head):
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "name": "backbone"},
            {"params": list(self.head.parameters()), "lr": lr_head, "name": "head"},
        ]


def make_config(run_dir: Path, epochs: int) -> TrainerConfig:
    return TrainerConfig(
        epochs=epochs, learning_rate=1e-3, backbone_lr=1e-4,
        output_dir=str(run_dir), checkpoint_dir=str(run_dir / "checkpoints"),
        tensorboard=False, csv_history=True, device="cpu",
        num_classes=len(CLASSES), class_names=list(CLASSES),
        early_stopping={"enabled": False}, seed=42, scheduler="none",
    )


def make_loader(seed: int, advance_epochs: int = 0) -> DataLoader:
    loader = DataLoader(
        RecordingDataset(), batch_size=4, shuffle=True,
        generator=get_generator(seed), worker_init_fn=seed_worker, num_workers=0)
    for _ in range(advance_epochs):
        # One training epoch consumes two draws from the loader's generator:
        # the base seed (when the iterator is created) and the permutation.
        for _ in loader:
            pass
    return loader


class StopAfterFirst(Exception):
    pass


class CrashAfterFirst(Trainer):
    def train_one_epoch(self, epoch: int):
        if epoch >= 1:
            raise StopAfterFirst
        return super().train_one_epoch(epoch)


def metrics_of(t) -> list[dict]:
    return [{k: round(float(v), 8) for k, v in row.items() if k in KEYS}
            for row in t.history.rows]


def head_weights(t) -> dict:
    return {k: [round(float(x), 8) for x in v.detach().flatten()[:32].tolist()]
            for k, v in t.model.state_dict().items() if "head" in k}


def execute(trainer: Trainer, epochs: int, crash: bool = False) -> list[list[int]]:
    """Run the trainer and return the sample order seen in each train epoch."""
    per_epoch: list[list[int]] = []
    original = trainer.train_one_epoch

    def wrapped(epoch: int):
        start = len(ORDER)
        if crash and epoch >= 1:
            raise StopAfterFirst
        result = original(epoch)
        per_epoch.append(ORDER[start:])
        return result

    trainer.train_one_epoch = wrapped  # type: ignore[method-assign]
    trainer.fit()
    return per_epoch


out: dict = {}
tmp = Path(tempfile.mkdtemp(prefix="audit_clean_"))

# -- A: uninterrupted --------------------------------------------------------
ORDER.clear()
seed_everything(42, deterministic=True)
trainer_a = Trainer(Model(), make_loader(42), make_loader(42), nn.CrossEntropyLoss(),
                    make_config(tmp / "A", 3), class_names=CLASSES)
order_a = execute(trainer_a, 3)
metrics_a = metrics_of(trainer_a)
weights_a = head_weights(trainer_a)

# -- the crashed run ---------------------------------------------------------
ORDER.clear()
seed_everything(42, deterministic=True)
dir_crash = tmp / "crash"
trainer_crash = Trainer(Model(), make_loader(42), make_loader(42), nn.CrossEntropyLoss(),
                         make_config(dir_crash, 3), class_names=CLASSES)
try:
    execute(trainer_crash, 3, crash=True)
except StopAfterFirst:
    pass
checkpoint = dir_crash / "checkpoints" / "last.pth"

# -- B: plain resume ---------------------------------------------------------
ORDER.clear()
seed_everything(42, deterministic=True)
trainer_b = Trainer(Model(), make_loader(42), make_loader(42), nn.CrossEntropyLoss(),
                    make_config(tmp / "B", 3), class_names=CLASSES)
order_b = execute(trainer_b, 3, crash=False)
trainer_b.fit(resume_from=checkpoint)  # will re-run; use the traced helper instead

# redo B properly with resume
ORDER.clear()
seed_everything(42, deterministic=True)
trainer_b2 = Trainer(Model(), make_loader(42), make_loader(42), nn.CrossEntropyLoss(),
                     make_config(tmp / "B2", 3), class_names=CLASSES)
original_b = trainer_b2.train_one_epoch
order_b2: list[list[int]] = []


def wrapped_b(epoch: int):
    start = len(ORDER)
    result = original_b(epoch)
    order_b2.append(ORDER[start:])
    return result


trainer_b2.train_one_epoch = wrapped_b  # type: ignore[method-assign]
trainer_b2.fit(resume_from=checkpoint)
metrics_b = metrics_of(trainer_b2)

# -- C: resume with the loader advanced by one epoch -------------------------
ORDER.clear()
seed_everything(42, deterministic=True)
trainer_c = Trainer(Model(), make_loader(42, advance_epochs=1), make_loader(42),
                    nn.CrossEntropyLoss(), make_config(tmp / "C", 3), class_names=CLASSES)
original_c = trainer_c.train_one_epoch
order_c: list[list[int]] = []


def wrapped_c(epoch: int):
    start = len(ORDER)
    result = original_c(epoch)
    order_c.append(ORDER[start:])
    return result


trainer_c.train_one_epoch = wrapped_c  # type: ignore[method-assign]
trainer_c.fit(resume_from=checkpoint)
metrics_c = metrics_of(trainer_c)

out["A_orders"] = order_a
out["B_resume_orders"] = order_b2
out["C_resume_orders"] = order_c
out["A_metrics"] = metrics_a
out["B_resume_metrics"] = metrics_b
out["C_resume_metrics"] = metrics_c

b_order_match = order_b2 and order_b2[0] == order_a[1]
c_order_match = order_c and order_c[0] == order_a[1]
b_metric_match = metrics_b[0:1] == [metrics_a[1]]
c_metric_match = metrics_c[0:1] == [metrics_a[1]]

out["verdict"] = {
    "B_epoch1_order_equals_A_epoch1": b_order_match,
    "C_epoch1_order_equals_A_epoch1": c_order_match,
    "B_epoch1_metrics_equal_A": b_metric_match,
    "C_epoch1_metrics_equal_A": c_metric_match,
    "B_weights_equal_A": head_weights(trainer_b2) == weights_a,
    "C_weights_equal_A": head_weights(trainer_c) == weights_a,
}
if not b_order_match and c_order_match:
    out["verdict"]["conclusion"] = (
        "Root cause confirmed. The checkpoint restores the torch/numpy/python RNG "
        "states, but not the DataLoader's shuffle-permutation generator state. A "
        "resumed run therefore replays the permutation sequence from the "
        "beginning and sees a different sample order than an uninterrupted run. "
        "Advancing the loader generator by the number of skipped epochs restores "
        "exact equality."
    )
elif not b_order_match:
    out["verdict"]["conclusion"] = (
        "A resumed run does not reproduce the uninterrupted run's sample order; "
        "advancing the loader generator by the skipped epochs did not restore it "
        "either, so more state is missing than the permutation."
    )
else:
    out["verdict"]["conclusion"] = (
        "A resumed run reproduces the uninterrupted run's sample order and metrics."
    )

shutil.rmtree(tmp, ignore_errors=True)
output_path("_audit_resume_clean.json").write_text(
    json.dumps(out, indent=2, default=str), encoding="utf-8")
print("WROTE")
