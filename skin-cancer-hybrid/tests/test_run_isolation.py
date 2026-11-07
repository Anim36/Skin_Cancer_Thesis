"""Tests for the run-isolation and backbone-provenance safeguards.

These cover the guarantees that keep a new experiment from silently mixing
with the artefacts of an aborted one:

* ``make_run_directory`` never reuses an existing directory;
* a checkpoint records how the backbone was initialised;
* resuming from a checkpoint of a different backbone or a different class
  mapping is refused instead of silently blending two experiments.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from training.cli_utils import make_run_directory
from training.trainer import Trainer, TrainerConfig


# ---------------------------------------------------------------------------
# A tiny dataset / model
# ---------------------------------------------------------------------------
class _TinyDataset(Dataset):
    def __init__(self, n: int = 16, num_classes: int = 3) -> None:
        generator = torch.Generator().manual_seed(7)
        self.images = torch.randn(n, 3, 32, 32, generator=generator)
        self.labels = torch.randint(0, num_classes, (n,), generator=generator)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return {
            "image": self.images[index],
            "label": self.labels[index],
            "metadata": torch.zeros(0),
            "sample_id": f"s{index}",
            "dataset": "tiny",
        }


class _FakeBackbone(torch.nn.Module):
    """A backbone that exposes the provenance attributes the trainer reads."""

    def __init__(self, fingerprint: str, pretrained: bool = True) -> None:
        super().__init__()
        self.model_name = "tf_efficientnetv2_s"
        self.pretrained = pretrained
        self.pretrained_source = "timm://tf_efficientnetv2_s.in1k"
        self.weight_fingerprint = fingerprint
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1),
            torch.nn.AdaptiveAvgPool2d(1),
        )
        self.feature_dim = 8

    def forward(self, images):
        return self.conv(images).flatten(1)


class _TinyModel(torch.nn.Module):
    def __init__(
        self, num_classes: int = 3, fingerprint: str = "aaaa", pretrained: bool = True
    ) -> None:
        super().__init__()
        self.backbone = _FakeBackbone(fingerprint, pretrained)
        self.head = torch.nn.Linear(8, num_classes)
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone, lr_head):
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "name": "backbone"},
            {"params": list(self.head.parameters()), "lr": lr_head, "name": "head"},
        ]


def _config(tmp_path: Path, epochs: int = 1, class_names=None) -> TrainerConfig:
    return TrainerConfig(
        epochs=epochs,
        learning_rate=1e-3,
        backbone_lr=1e-4,
        output_dir=str(tmp_path),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        tensorboard=False,
        csv_history=True,
        device="cpu",
        num_classes=3,
        class_names=class_names or ["a", "b", "c"],
        early_stopping={"enabled": False},
    )


@pytest.fixture
def tiny_setup(tmp_path):
    dataset = _TinyDataset()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    config = _config(tmp_path, epochs=1)
    return dataset, loader, config


# ---------------------------------------------------------------------------
# Run directory isolation
# ---------------------------------------------------------------------------
class _StubConfig:
    """Minimal stand-in for the project configuration."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir
        self.saved: list[Path] = []

    def get(self, key: str, default=None):
        if key == "project.output_dir":
            return self.output_dir
        return default

    def save(self, path: Path) -> None:
        self.saved.append(Path(path))


class TestRunDirectoryIsolation:
    def test_two_runs_do_not_share_a_directory(self, tmp_path):
        config = _StubConfig(str(tmp_path))

        first = make_run_directory(config, "baseline")
        second = make_run_directory(config, "baseline")

        assert first != second, "a second run must not reuse the first directory"
        assert first.exists() and second.exists()

    def test_the_previous_run_is_left_intact(self, tmp_path):
        config = _StubConfig(str(tmp_path))

        first = make_run_directory(config, "baseline")
        marker = first / "checkpoints" / "last.pth"
        marker.write_bytes(b"old-checkpoint")

        make_run_directory(config, "baseline")

        assert marker.exists(), "the previous run's checkpoint must survive"
        assert marker.read_bytes() == b"old-checkpoint"

    def test_the_new_directory_starts_empty(self, tmp_path):
        config = _StubConfig(str(tmp_path))

        first = make_run_directory(config, "baseline")
        (first / "checkpoints" / "last.pth").write_bytes(b"old")
        (first / "training_history.csv").write_text("epoch,loss\n0,1.0\n", encoding="utf-8")

        second = make_run_directory(config, "baseline")

        assert not (second / "checkpoints" / "last.pth").exists()
        assert not (second / "training_history.csv").exists()

    def test_the_directory_name_carries_the_run_name(self, tmp_path):
        config = _StubConfig(str(tmp_path))

        run_dir = make_run_directory(config, "baseline")

        assert run_dir.name.startswith("baseline")
        assert run_dir.parent == tmp_path

    def test_a_deterministic_path_is_still_possible(self, tmp_path):
        config = _StubConfig(str(tmp_path))

        run_dir = make_run_directory(config, "baseline", unique_suffix=False)

        assert run_dir == tmp_path / "baseline"


# ---------------------------------------------------------------------------
# Checkpoint provenance
# ---------------------------------------------------------------------------
class TestCheckpointProvenance:
    def test_the_checkpoint_records_the_backbone_provenance(self, tiny_setup, tmp_path):
        dataset, loader, config = tiny_setup
        model = _TinyModel(fingerprint="fp-pretrained")
        trainer = Trainer(
            model, loader, loader, torch.nn.CrossEntropyLoss(), config,
            class_names=["a", "b", "c"],
        )
        trainer.fit()

        payload = torch.load(
            Path(config.checkpoint_dir) / "last.pth", map_location="cpu", weights_only=False
        )
        provenance = payload["backbone_provenance"]

        assert provenance["weight_fingerprint"] == "fp-pretrained"
        assert provenance["pretrained"] is True
        assert provenance["name"] == "tf_efficientnetv2_s"
        assert provenance["source"]

    def test_both_checkpoints_carry_the_provenance(self, tiny_setup):
        dataset, loader, config = tiny_setup
        model = _TinyModel(fingerprint="fp-pretrained")
        trainer = Trainer(
            model, loader, loader, torch.nn.CrossEntropyLoss(), config,
            class_names=["a", "b", "c"],
        )
        trainer.fit()

        for name in ("best.pth", "last.pth"):
            payload = torch.load(
                Path(config.checkpoint_dir) / name, map_location="cpu", weights_only=False
            )
            assert payload["backbone_provenance"]["weight_fingerprint"] == "fp-pretrained"


# ---------------------------------------------------------------------------
# Resume safety
# ---------------------------------------------------------------------------
class TestResumeSafety:
    def test_resuming_from_a_different_backbone_is_refused(self, tiny_setup):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        other = Trainer(
            _TinyModel(fingerprint="fp-random"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        with pytest.raises(ValueError, match="different backbone weights"):
            other.fit(resume_from=checkpoint)

    def test_resuming_from_a_different_pretrained_flag_is_refused(self, tiny_setup):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-same", pretrained=True), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        other = Trainer(
            _TinyModel(fingerprint="fp-same", pretrained=False), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        with pytest.raises(ValueError, match="pretrained"):
            other.fit(resume_from=checkpoint)

    def test_resuming_with_a_different_class_mapping_is_refused(self, tiny_setup):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["x", "y", "z"],
        )
        with pytest.raises(ValueError, match="class mapping"):
            other.fit(resume_from=checkpoint)

    def test_a_matching_checkpoint_can_still_be_resumed(self, tiny_setup):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        config2 = TrainerConfig(**{**config.__dict__, "epochs": 2})
        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config2, class_names=["a", "b", "c"],
        )
        summary = other.fit(resume_from=checkpoint)

        # The checkpoint was written after epoch 0, so the resumed run starts
        # at epoch 1 - the run continues instead of restarting.
        assert other.start_epoch == 1
        assert summary["best_epoch"] >= 0

    def test_a_legacy_checkpoint_without_provenance_is_refused(self, tiny_setup):
        """A checkpoint without provenance must not be blended into a new run."""
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.pop("backbone_provenance", None)
        torch.save(payload, checkpoint)

        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        with pytest.raises(ValueError, match="no backbone provenance"):
            other.fit(resume_from=checkpoint)

    def test_a_legacy_checkpoint_can_be_resumed_with_an_explicit_opt_in(
        self, tiny_setup
    ):
        """A deliberate resume of an unverifiable checkpoint stays possible."""
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.pop("backbone_provenance", None)
        torch.save(payload, checkpoint)

        lenient = TrainerConfig(
            **{**config.__dict__, "epochs": 2, "allow_unverified_resume": True}
        )
        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), lenient, class_names=["a", "b", "c"],
        )
        summary = other.fit(resume_from=checkpoint)

        assert summary["epochs_run"] >= 1
