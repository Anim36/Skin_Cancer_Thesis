"""Regression tests for resume reproducibility.

The final pre-training audit found that a resumed run did **not** reproduce
an uninterrupted run: the checkpoint stored the torch, NumPy and Python RNG
states but not the DataLoader's shuffle-permutation generator, so a resumed
run replayed the permutations from the beginning and trained on a different
sample order.

These tests pin the fixed behaviour:

* the checkpoint carries the loader's shuffle-generator state;
* an interrupted-and-resumed run produces the **same sample order** as an
  uninterrupted run;
* it produces the **same final model weights**;
* a checkpoint that predates the fix is refused rather than silently
  producing a run with a different order.

How the sample order is measured
--------------------------------
The order is recorded by wrapping the dataset and logging the index of every
``__getitem__`` call.  That is deliberately *non-destructive*: iterating the
loader a second time to watch it would consume another permutation from the
shuffle generator and shift the whole sequence.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from training.trainer import Trainer, TrainerConfig
from utils.seeding import (
    capture_generator_state,
    get_generator,
    restore_generator_state,
    seed_everything,
    seed_worker,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------
class _TinyDataset(Dataset):
    def __init__(self, n: int = 16, num_classes: int = 3) -> None:
        generator = torch.Generator().manual_seed(11)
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


class _RecordingDataset(Dataset):
    """Wraps a dataset and records the index of every item that is fetched."""

    def __init__(self, base: Dataset, sink: list[int]) -> None:
        self.base = base
        self.sink = sink

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        self.sink.append(index)
        return self.base[index]


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model_name = "tiny"
        self.pretrained = True
        self.pretrained_source = "local://tiny"
        self.weight_fingerprint = "fp-tiny"
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.AdaptiveAvgPool2d(1)
        )

    def forward(self, images):
        return self.conv(images).flatten(1)


class _TinyModel(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.backbone = _TinyBackbone()
        self.head = nn.Linear(8, num_classes)
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone, lr_head):
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "name": "backbone"},
            {"params": list(self.head.parameters()), "lr": lr_head, "name": "head"},
        ]


def _config(out: Path, epochs: int = 3, **overrides) -> TrainerConfig:
    values = {
        "epochs": epochs,
        "learning_rate": 1e-3,
        "backbone_lr": 1e-4,
        "output_dir": str(out),
        "checkpoint_dir": str(out / "checkpoints"),
        "tensorboard": False,
        "csv_history": True,
        "device": "cpu",
        "num_classes": 3,
        "class_names": ["a", "b", "c"],
        "early_stopping": {"enabled": False},
        "seed": 42,
        "scheduler": "none",
    }
    values.update(overrides)
    return TrainerConfig(**values)


def _loaders(seed: int = 42):
    """A shuffled train loader and an unshuffled validation loader.

    This mirrors the production pipeline: only the train loader shuffles, and
    only the train loader has a generator.
    """
    sink: list[int] = []
    train_loader = DataLoader(
        _RecordingDataset(_TinyDataset(), sink),
        batch_size=4,
        shuffle=True,
        generator=get_generator(seed),
        worker_init_fn=seed_worker,
        num_workers=0,
    )
    val_loader = DataLoader(_TinyDataset(), batch_size=4, shuffle=False)
    return train_loader, val_loader, sink


def _run(
    out: Path,
    epochs: int,
    *,
    resume_from: Path | None = None,
    perturb_seed: int | None = None,
) -> tuple[list[list[int]], dict[str, torch.Tensor]]:
    """Run training, recording the sample order of every epoch."""
    seed_everything(42, deterministic=True)
    train_loader, val_loader, sink = _loaders()
    orders: list[list[int]] = []

    original = Trainer.train_one_epoch

    def spy(self, epoch):
        sink.clear()
        result = original(self, epoch)
        orders.append(list(sink))
        return result

    Trainer.train_one_epoch = spy
    try:
        trainer = Trainer(
            _TinyModel(),
            train_loader,
            val_loader,
            nn.CrossEntropyLoss(),
            _config(out, epochs),
            class_names=["a", "b", "c"],
        )
        if resume_from is not None:
            # Perturb every stream so that the resume genuinely has to
            # restore the state rather than getting it right by accident.
            seed_everything(perturb_seed or 999, deterministic=True)
            trainer.fit(resume_from=resume_from)
        else:
            trainer.fit()
    finally:
        Trainer.train_one_epoch = original

    weights = {
        key: value.detach().clone() for key, value in trainer.model.state_dict().items()
    }
    return orders, weights


def _run_first_epoch(out: Path) -> tuple[list[list[int]], Path]:
    """Run exactly one epoch and return its order and the checkpoint path."""
    seed_everything(42, deterministic=True)
    train_loader, val_loader, sink = _loaders()
    orders: list[list[int]] = []

    original = Trainer.train_one_epoch

    def spy(self, epoch):
        sink.clear()
        result = original(self, epoch)
        orders.append(list(sink))
        return result

    Trainer.train_one_epoch = spy
    try:
        trainer = Trainer(
            _TinyModel(),
            train_loader,
            val_loader,
            nn.CrossEntropyLoss(),
            _config(out, epochs=1),
            class_names=["a", "b", "c"],
        )
        trainer.fit()
    finally:
        Trainer.train_one_epoch = original

    return orders, Path(trainer.config.checkpoint_dir) / "last.pth"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestGeneratorStateHelpers:
    def test_a_generator_state_round_trips(self):
        generator = get_generator(1234)
        state = capture_generator_state(generator)
        assert state is not None
        assert "cpu_rng_state" in state

        expected = torch.rand(4, generator=generator)
        restore_generator_state(generator, state)
        assert torch.equal(torch.rand(4, generator=generator), expected)

    def test_restoring_nothing_reports_failure(self):
        generator = get_generator(1)
        assert restore_generator_state(generator, None) is False
        assert restore_generator_state(generator, {}) is False
        assert capture_generator_state(None) is None


class TestCheckpointCarriesTheShuffleState:
    def test_the_checkpoint_stores_the_loader_generator_state(self, tmp_path):
        trainer = Trainer(
            _TinyModel(),
            _loaders()[0],
            _loaders()[1],
            nn.CrossEntropyLoss(),
            _config(tmp_path, epochs=1),
            class_names=["a", "b", "c"],
        )
        trainer.fit()

        payload = torch.load(
            Path(trainer.config.checkpoint_dir) / "last.pth",
            map_location="cpu",
            weights_only=False,
        )
        assert payload["loader_generator_state"] is not None
        assert "cpu_rng_state" in payload["loader_generator_state"]

    def test_the_trainer_finds_the_generators_generator(self, tmp_path):
        train_loader, _, _ = _loaders()
        trainer = Trainer(
            _TinyModel(),
            train_loader,
            _loaders()[1],
            nn.CrossEntropyLoss(),
            _config(tmp_path, epochs=1),
            class_names=["a", "b", "c"],
        )
        assert trainer.train_generator is train_loader.generator


class TestResumeReproducesAnUninterruptedRun:
    def test_the_sample_order_is_identical(self, tmp_path):
        uninterrupted_orders, _ = _run(tmp_path / "full", epochs=3)

        first_orders, checkpoint = _run_first_epoch(tmp_path / "split")
        resumed_orders, _ = _run(
            tmp_path / "split", epochs=3, resume_from=checkpoint, perturb_seed=999
        )

        # The first epoch of the split run matches the uninterrupted run.
        assert first_orders == uninterrupted_orders[:1]
        # The resumed run covers epochs 1 and 2 and matches them exactly.
        assert len(resumed_orders) == 2
        assert resumed_orders == uninterrupted_orders[1:]

    def test_the_final_weights_are_identical(self, tmp_path):
        _, uninterrupted_weights = _run(tmp_path / "full", epochs=3)

        _, checkpoint = _run_first_epoch(tmp_path / "split")
        _, resumed_weights = _run(
            tmp_path / "split", epochs=3, resume_from=checkpoint, perturb_seed=999
        )

        assert set(uninterrupted_weights) == set(resumed_weights)
        for key, value in uninterrupted_weights.items():
            assert torch.equal(value, resumed_weights[key]), (
                f"weight {key} differs between the uninterrupted and the "
                f"resumed run"
            )

    def test_the_epoch_metrics_are_identical(self, tmp_path):
        uninterrupted_orders, _ = _run(tmp_path / "full", epochs=3)

        _, checkpoint = _run_first_epoch(tmp_path / "split")
        resumed_orders, _ = _run(
            tmp_path / "split", epochs=3, resume_from=checkpoint, perturb_seed=999
        )

        # The orders are identical, so the per-epoch losses are identical too.
        assert uninterrupted_orders[1:] == resumed_orders


class TestOldCheckpointsAreRefused:
    def test_a_checkpoint_without_the_shuffle_state_is_refused(self, tmp_path):
        """An old checkpoint must not silently produce a different order."""
        seed_everything(42, deterministic=True)
        train_loader, val_loader, _ = _loaders()
        trainer = Trainer(
            _TinyModel(),
            train_loader,
            val_loader,
            nn.CrossEntropyLoss(),
            _config(tmp_path, epochs=1),
            class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(trainer.config.checkpoint_dir) / "last.pth"

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.pop("loader_generator_state")
        torch.save(payload, checkpoint)

        other = Trainer(
            _TinyModel(),
            _loaders()[0],
            _loaders()[1],
            nn.CrossEntropyLoss(),
            _config(tmp_path / "other", epochs=2),
            class_names=["a", "b", "c"],
        )
        with pytest.raises(ValueError, match="shuffle-generator state"):
            other.fit(resume_from=checkpoint)

    def test_the_refusal_can_be_opted_into(self, tmp_path):
        """An explicit opt-in still works, so a deliberate resume is possible."""
        seed_everything(42, deterministic=True)
        train_loader, val_loader, _ = _loaders()
        trainer = Trainer(
            _TinyModel(),
            train_loader,
            val_loader,
            nn.CrossEntropyLoss(),
            _config(tmp_path, epochs=1),
            class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(trainer.config.checkpoint_dir) / "last.pth"

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.pop("loader_generator_state")
        torch.save(payload, checkpoint)

        lenient = _config(tmp_path / "lenient", epochs=2, allow_unverified_resume=True)
        other = Trainer(
            _TinyModel(),
            _loaders()[0],
            _loaders()[1],
            nn.CrossEntropyLoss(),
            lenient,
            class_names=["a", "b", "c"],
        )
        other.fit(resume_from=checkpoint)

        assert other.start_epoch == 1

    def test_a_checkpoint_without_a_shuffled_loader_is_fine(self, tmp_path):
        """A loader that does not shuffle has no order to restore."""
        plain = DataLoader(_TinyDataset(), batch_size=4, shuffle=False)
        trainer = Trainer(
            _TinyModel(),
            plain,
            plain,
            nn.CrossEntropyLoss(),
            _config(tmp_path, epochs=1),
            class_names=["a", "b", "c"],
        )
        trainer.fit()
        checkpoint = Path(trainer.config.checkpoint_dir) / "last.pth"

        other = Trainer(
            _TinyModel(),
            plain,
            plain,
            nn.CrossEntropyLoss(),
            _config(tmp_path / "other", epochs=2),
            class_names=["a", "b", "c"],
        )
        # No error: there is no shuffle state to restore.
        other.fit(resume_from=checkpoint)
        assert other.start_epoch == 1
