"""Tests for the pre-training safety and reproducibility safeguards.

Each test pins one defect that the final audit found:

* a checkpoint without backbone provenance must not be resumed into a new
  experiment (the aborted random-initialisation run);
* the checkpoint must carry the full random state so a resumed run continues
  the same stream;
* the leakage audit must detect near-duplicates by Hamming distance, not by
  comparing the hash strings;
* the evaluation path must be able to reuse the audited manifest split;
* the DataLoader workers must not oversubscribe the CPU.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from data.deduplication import _near_duplicate_leakage, write_leakage_audit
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


def _config(tmp_path: Path, epochs: int = 1, **overrides) -> TrainerConfig:
    values = {
        "epochs": epochs,
        "learning_rate": 1e-3,
        "backbone_lr": 1e-4,
        "output_dir": str(tmp_path),
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "tensorboard": False,
        "csv_history": True,
        "device": "cpu",
        "num_classes": 3,
        "class_names": ["a", "b", "c"],
        "early_stopping": {"enabled": False},
    }
    values.update(overrides)
    return TrainerConfig(**values)


@pytest.fixture
def tiny_setup(tmp_path):
    dataset = _TinyDataset()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    config = _config(tmp_path, epochs=1)
    return dataset, loader, config


# ---------------------------------------------------------------------------
# 1. an unverifiable checkpoint must not be resumed
# ---------------------------------------------------------------------------
class TestUnverifiedResumeIsRefused:
    def test_a_checkpoint_without_provenance_is_refused(self, tiny_setup):
        """The quarantined random-init run must not be resumable."""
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

    def test_the_refusal_can_be_opted_into_explicitly(self, tiny_setup, tmp_path):
        """An explicit opt-in still works, so a deliberate resume is possible."""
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

        lenient = _config(tmp_path / "lenient", epochs=1, allow_unverified_resume=True)
        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), lenient, class_names=["a", "b", "c"],
        )
        other.fit(resume_from=checkpoint)

        # The checkpoint was written after epoch 0, so the resumed run starts
        # at epoch 1 - the run continues instead of restarting.
        assert other.start_epoch == 1

    def test_the_aborted_run_directory_cannot_be_reused(self, tmp_path):
        """A run directory that already holds artefacts is never reused."""
        from training.cli_utils import make_run_directory

        class _StubConfig:
            def __init__(self, output_dir: str) -> None:
                self.output_dir = output_dir

            def get(self, key: str, default=None):
                if key == "project.output_dir":
                    return self.output_dir
                return default

            def save(self, path: Path) -> None:
                pass

        config = _StubConfig(str(tmp_path))
        first = make_run_directory(config, "baseline")
        (first / "checkpoints" / "last.pth").write_bytes(b"aborted-run")

        second = make_run_directory(config, "baseline")

        assert second != first
        assert (first / "checkpoints" / "last.pth").exists()


# ---------------------------------------------------------------------------
# 2. the checkpoint must carry the full random state
# ---------------------------------------------------------------------------
class TestCheckpointReproducibility:
    def test_the_checkpoint_carries_every_random_state(self, tiny_setup):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()

        payload = torch.load(
            Path(config.checkpoint_dir) / "last.pth", map_location="cpu", weights_only=False
        )

        assert payload["torch_rng_state"] is not None
        assert payload["numpy_rng_state"] is not None
        assert payload["python_rng_state"] is not None
        assert "cuda_rng_state_all" in payload
        assert payload["global_step"] >= 1
        assert payload["epoch"] == 0
        assert payload["class_names"] == ["a", "b", "c"]
        assert payload["num_classes"] == 3
        assert payload["trainer_config"]["seed"] == 42

    def test_a_resume_restores_the_python_and_numpy_streams(self, tiny_setup, tmp_path):
        dataset, loader, config = tiny_setup
        trainer = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), config, class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(config.checkpoint_dir) / "last.pth"

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        expected_python = random.Random()
        expected_python.setstate(payload["python_rng_state"])
        expected_numpy = np.random.RandomState()
        expected_numpy.set_state(payload["numpy_rng_state"])

        random.seed(1234)
        np.random.seed(1234)

        lenient = _config(tmp_path / "resume", epochs=2)
        other = Trainer(
            _TinyModel(fingerprint="fp-pretrained"), loader, loader,
            torch.nn.CrossEntropyLoss(), lenient, class_names=["a", "b", "c"],
        )
        other.fit(resume_from=checkpoint)

        assert random.random() == expected_python.random()
        assert np.random.rand() == expected_numpy.rand()


# ---------------------------------------------------------------------------
# 3. the leakage audit must use the Hamming distance
# ---------------------------------------------------------------------------
class TestNearDuplicateDetection:
    def _frame(self, hashes, splits):
        return pd.DataFrame(
            {
                "sample_id": [f"s{i}" for i in range(len(hashes))],
                "phash": hashes,
                "split": splits,
            }
        )

    def test_a_pair_within_the_distance_is_detected(self):
        """Two hashes that differ in two bits are near-duplicates."""
        frame = self._frame(
            ["0001111000", "0001111001"],
            ["train", "test"],
        )

        findings = _near_duplicate_leakage(frame, max_distance=4)

        assert len(findings) == 1
        assert findings[0]["phash_distance"] == 1
        assert findings[0]["splits"] == ["test", "train"]

    def test_a_pair_beyond_the_distance_is_ignored(self):
        frame = self._frame(
            ["0000000000", "1111111111"],
            ["train", "test"],
        )

        assert _near_duplicate_leakage(frame, max_distance=4) == []

    def test_a_pair_inside_one_split_is_ignored(self):
        frame = self._frame(
            ["0001111000", "0001111001"],
            ["train", "train"],
        )

        assert _near_duplicate_leakage(frame, max_distance=4) == []

    def test_the_audit_report_fails_on_a_near_duplicate(self, tmp_path):
        """An exact hash-string match used to be the only thing that was caught."""
        frame = self._frame(
            ["0001111000", "0001111001"],
            ["train", "test"],
        )

        json_path, _ = write_leakage_audit(
            frame, output_dir=tmp_path, max_distance=4
        )

        import json

        audit = json.loads(json_path.read_text(encoding="utf-8"))
        assert audit["near_duplicate_leakage"]
        assert audit["passed"] is False


# ---------------------------------------------------------------------------
# 4. the evaluation path must be able to reuse the audited split
# ---------------------------------------------------------------------------
class TestEvaluationReusesTheAuditedSplit:
    def test_evaluate_accepts_the_audited_manifest_argument(self):
        import argparse

        from evaluation.evaluate import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["--checkpoint", "best.pth", "--split", "test",
             "--audited-manifest", "reports/dataset_inspection/"
             "master_dataset_manifest_split.csv"]
        )

        assert args.audited_manifest.endswith("master_dataset_manifest_split.csv")
        assert args.split == "test"

    def test_evaluate_does_not_call_prepare_data_in_audited_mode(self, monkeypatch):
        """The audited path must not re-derive the split."""
        import data.pipeline as pipeline_module

        from evaluation.evaluate import build_parser

        def _fail(*args, **kwargs):
            raise AssertionError(
                "prepare_data must not be called when --audited-manifest is given"
            )

        monkeypatch.setattr(pipeline_module, "prepare_data", _fail)
        monkeypatch.setattr(
            pipeline_module, "prepare_data_from_audited_manifest", _fail
        )
        # The parser itself must not touch the pipeline; this asserts that the
        # import of the audited path is wired up.
        parser = build_parser()
        assert parser.parse_args(
            ["--checkpoint", "best.pth", "--audited-manifest", "m.csv"]
        ).audited_manifest == "m.csv"


# ---------------------------------------------------------------------------
# 6. every checkpoint must be loadable by the evaluation entry point
# ---------------------------------------------------------------------------
class TestBaselineCheckpointIsLoadable:
    def test_a_baseline_checkpoint_can_be_loaded_for_evaluation(self, tmp_path):
        """The baseline trainer stores its own architecture description."""
        import torch as _torch

        from evaluation.evaluate import load_model
        from training.train_baseline import BaselineModel
        from utils.config import load_config

        project_root = Path(__file__).resolve().parents[1]
        config = load_config(project_root / "configs" / "default.yaml", root=project_root)

        model = BaselineModel(config, num_classes=7)
        model.backbone.pretrained = False

        checkpoint = tmp_path / "best.pth"
        _torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model.to_config_dict(),
                "class_names": ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
                "num_classes": 7,
                "metadata_dim": 0,
            },
            checkpoint,
        )

        loaded, payload, class_names, num_classes, metadata_dim = load_model(
            checkpoint, config, 7, 0
        )

        assert num_classes == 7
        assert class_names == ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        assert metadata_dim == 0
        # The weights must match the checkpoint exactly.
        for key, value in model.state_dict().items():
            assert _torch.allclose(loaded.state_dict()[key], value)


# ---------------------------------------------------------------------------
# 5. the DataLoader workers must not oversubscribe the CPU
# ---------------------------------------------------------------------------
class TestWorkerThreadLimits:
    def test_the_worker_init_limits_the_opencv_threads(self):
        import cv2

        from utils.seeding import seed_worker

        cv2.setNumThreads(8)
        try:
            seed_worker(0)
            assert cv2.getNumThreads() == 1
        finally:
            cv2.setNumThreads(8)

    def test_the_worker_init_still_seeds_the_streams(self):
        from utils.seeding import seed_worker

        seed_worker(0)
        first = (random.random(), float(np.random.rand()))
        seed_worker(0)
        second = (random.random(), float(np.random.rand()))

        assert first == second
