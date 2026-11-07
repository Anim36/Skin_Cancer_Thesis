"""Live verification of the resume guards using the REAL backbone and the real Trainer.

The synthetic tests in ``tests/test_run_isolation.py`` use a fake backbone.  This
script exercises the production path: an actual ``tf_efficientnetv2_s`` backbone
(pretrained and from-scratch), a real ``Trainer``, and real checkpoints.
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
from training.cli_utils import make_run_directory  # noqa: E402
from training.trainer import Trainer, TrainerConfig  # noqa: E402
from utils.seeding import seed_everything  # noqa: E402

CLASSES = ["MEL", "NV", "BCC"]


class TinyDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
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


class RealModel(nn.Module):
    def __init__(self, pretrained: bool, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.backbone = EfficientNetV2Backbone(
            BackboneConfig(name="tf_efficientnetv2_s", pretrained=pretrained)
        )
        self.head = build_classifier_head(self.backbone.feature_dim, num_classes)
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone, lr_head):
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "name": "backbone"},
            {"params": list(self.head.parameters()), "lr": lr_head, "name": "head"},
        ]


def make_config(run_dir: Path, classes, allow_unverified_resume: bool = False) -> TrainerConfig:
    return TrainerConfig(
        epochs=1,
        learning_rate=1e-3,
        backbone_lr=1e-4,
        output_dir=str(run_dir),
        checkpoint_dir=str(run_dir / "checkpoints"),
        tensorboard=False,
        csv_history=False,
        device="cpu",
        num_classes=len(classes),
        class_names=list(classes),
        early_stopping={"enabled": False},
        allow_unverified_resume=allow_unverified_resume,
    )


out: dict = {}
tmp = Path(tempfile.mkdtemp(prefix="audit_resume_"))

dataset = TinyDataset()
loader = DataLoader(dataset, batch_size=4, shuffle=False)

# -- 1. a real checkpoint from a real pretrained run --------------------------
seed_everything(42, deterministic=True)
run_a = tmp / "run_a"
trainer_a = Trainer(
    RealModel(pretrained=True), loader, loader, nn.CrossEntropyLoss(),
    make_config(run_a, CLASSES), class_names=CLASSES,
)
trainer_a.fit()
checkpoint = run_a / "checkpoints" / "last.pth"
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
out["checkpoint"] = {
    "backbone_provenance": payload.get("backbone_provenance"),
    "class_names": payload.get("class_names"),
    "global_step": payload.get("global_step"),
    "rng_states_present": {
        "torch": payload.get("torch_rng_state") is not None,
        "numpy": payload.get("numpy_rng_state") is not None,
        "python": payload.get("python_rng_state") is not None,
        "cuda": payload.get("cuda_rng_state_all") is not None,
    },
    "best_and_last_carry_provenance": all(
        "backbone_provenance" in torch.load(
            run_a / "checkpoints" / name, map_location="cpu", weights_only=False
        )
        for name in ("best.pth", "last.pth")
    ),
}


def attempt(label: str, *, checkpoint_path: Path, pretrained: bool = True,
            classes=None, allow_unverified_resume: bool = False):
    classes = classes or CLASSES
    seed_everything(42, deterministic=True)
    run_dir = tmp / f"probe_{label}"
    trainer = Trainer(
        RealModel(pretrained=pretrained), loader, loader, nn.CrossEntropyLoss(),
        make_config(run_dir, classes, allow_unverified_resume), class_names=classes,
    )
    try:
        trainer.fit(resume_from=checkpoint_path)
        return {"outcome": "accepted"}
    except ValueError as exc:
        message = str(exc)
        reason = (
            "different backbone weights" if "different backbone weights" in message
            else "different pretrained flag" if "pretrained" in message
            else "different class mapping" if "class mapping" in message
            else "no backbone provenance" if "no backbone provenance" in message
            else "other"
        )
        return {"outcome": "refused", "reason": reason, "message": message[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"outcome": type(exc).__name__, "message": str(exc)[:200]}


out["resume_guards"] = {
    "matching_checkpoint_and_backbone": attempt(
        "match", checkpoint_path=checkpoint, pretrained=True
    ),
    "different_backbone_random_init": attempt(
        "random", checkpoint_path=checkpoint, pretrained=False
    ),
    "different_class_mapping": attempt(
        "classes", checkpoint_path=checkpoint, classes=["MEL", "NV", "BCC", "AKIEC"]
    ),
}

legacy = tmp / "legacy.pth"
legacy_payload = dict(payload)
legacy_payload.pop("backbone_provenance", None)
torch.save(legacy_payload, legacy)
out["resume_guards"]["checkpoint_without_provenance"] = attempt(
    "legacy", checkpoint_path=legacy
)
out["resume_guards"]["checkpoint_without_provenance_explicit_opt_in"] = attempt(
    "legacy_optin", checkpoint_path=legacy, allow_unverified_resume=True
)

# -- 2. run isolation ---------------------------------------------------------
class StubConfig:
    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir

    def get(self, key, default=None):
        return self.output_dir if key == "project.output_dir" else default

    def save(self, path):
        Path(path).write_text("project: {}\n", encoding="utf-8")


dir_a = make_run_directory(StubConfig(str(tmp / "runs")), "baseline")
dir_b = make_run_directory(StubConfig(str(tmp / "runs")), "baseline")
out["run_isolation"] = {
    "first": dir_a.name,
    "second": dir_b.name,
    "different_directories": dir_a != dir_b,
    "first_directory_contents": sorted(p.name for p in dir_a.iterdir()),
    "previous_run_untouched": (dir_a / "checkpoints").exists()
    and not any((dir_a / "checkpoints").iterdir()),
}

shutil.rmtree(tmp, ignore_errors=True)
output_path("_audit_resume_live.json").write_text(
    json.dumps(out, indent=2, default=str), encoding="utf-8"
)
print(f"WROTE {output_path('_audit_resume_live.json')}")
