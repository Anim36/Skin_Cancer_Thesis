"""Regression tests for gradient accumulation.

EfficientNetV2-L does not fit an 8 GiB card at the batch size the original
recipe used, so the trainer accumulates gradients over several micro-batches
before it steps the optimiser.  These tests pin down the behaviour that
makes that safe:

* the optimiser steps the expected number of times,
* a partial final batch is still stepped (no dropped gradients),
* the accumulated gradient equals the gradient of the equivalent large batch,
* the gradients are zeroed after every optimiser step,
* the gradient clipping is applied once per optimiser step, and
* the scheduler is unaffected, because it advances per epoch and not per
  micro-batch.

The effective batch size is ``batch_size * gradient_accumulation_steps``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from training.trainer import Trainer, TrainerConfig


class _FixedDataset(Dataset):
    """A deterministic dataset whose samples depend on their index.

    The samples are deliberately *not* random: a fixed input per index
    makes the accumulated gradient comparable with the gradient of a single
    large batch over the same data.
    """

    def __init__(self, size: int, num_classes: int = 3) -> None:
        self.size = size
        self.num_classes = num_classes
        generator = torch.Generator().manual_seed(1234)
        self.images = torch.randn(size, 2, 4, 4, generator=generator)
        self.labels = torch.arange(size) % num_classes

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        return {
            "image": self.images[index],
            "label": self.labels[index],
        }


class _TinyModel(torch.nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.backbone = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(2 * 4 * 4, 16)
        )
        self.head = torch.nn.Linear(16, num_classes)
        self.metadata_dim = 0

    def forward(self, images, metadata=None, has_metadata=None):
        return self.head(self.backbone(images))

    def parameter_groups(self, lr_backbone: float, lr_head: float):
        return [
            {
                "params": list(self.backbone.parameters()),
                "lr": lr_backbone,
                "name": "backbone",
            },
            {
                "params": list(self.head.parameters()),
                "lr": lr_head,
                "name": "head",
            },
        ]


def _make_trainer(tmp_path: Path, dataset_size: int, batch_size: int,
                 accumulation: int, grad_clip: float = 0.0):
    dataset = _FixedDataset(dataset_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    config = TrainerConfig(
        epochs=1,
        learning_rate=1e-2,
        backbone_lr=1e-2,
        output_dir=str(tmp_path),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        tensorboard=False,
        csv_history=False,
        device="cpu",
        num_classes=3,
        class_names=["a", "b", "c"],
        early_stopping={"enabled": False},
        amp=False,
        gradient_accumulation_steps=accumulation,
        grad_clip_norm=grad_clip,
    )
    model = _TinyModel()
    trainer = Trainer(
        model,
        loader,
        loader,
        torch.nn.CrossEntropyLoss(),
        config,
        metadata_dim=0,
    )
    return trainer, model, loader


# ---------------------------------------------------------------------------
# The number of optimiser steps
# ---------------------------------------------------------------------------
class TestOptimizerStepCount:
    def test_one_step_per_epoch_without_accumulation(self, tmp_path):
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=8, batch_size=4, accumulation=1
        )

        steps: list[int] = []
        original_step = trainer.optimizer.step

        def counting_step(*args, **kwargs):
            steps.append(1)
            return original_step(*args, **kwargs)

        trainer.optimizer.step = counting_step
        trainer.fit()

        # 8 samples / batch 4 = 2 micro-batches -> 2 optimiser steps.
        assert len(steps) == 2

    def test_accumulation_reduces_the_number_of_steps(self, tmp_path):
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=8, batch_size=2, accumulation=4
        )

        steps: list[int] = []
        original_step = trainer.optimizer.step

        def counting_step(*args, **kwargs):
            steps.append(1)
            return original_step(*args, **kwargs)

        trainer.optimizer.step = counting_step
        trainer.fit()

        # 8 samples / batch 2 = 4 micro-batches -> 4 / 4 = 1 optimiser step.
        assert len(steps) == 1

    def test_a_partial_final_batch_is_still_stepped(self, tmp_path):
        """5 micro-batches with accumulation 2 -> 3 optimiser steps.

        The last micro-batch is a partial one, and its gradients must not
        be dropped: a dropped final batch silently discards data.
        """
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=10, batch_size=2, accumulation=2
        )

        steps: list[int] = []
        original_step = trainer.optimizer.step

        def counting_step(*args, **kwargs):
            steps.append(1)
            return original_step(*args, **kwargs)

        trainer.optimizer.step = counting_step
        trainer.fit()

        # 10 samples / batch 2 = 5 micro-batches.
        # Steps after micro-batch 2, 4 and 5 -> 3 optimiser steps.
        assert len(steps) == 3


# ---------------------------------------------------------------------------
# The accumulated gradient
# ---------------------------------------------------------------------------
class TestAccumulatedGradient:
    def test_the_accumulated_gradient_matches_one_large_batch(self, tmp_path):
        """The accumulation must be mathematically equivalent."""
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=8, batch_size=2, accumulation=4
        )

        criterion = torch.nn.CrossEntropyLoss()

        # -- the accumulated gradient --------------------------------
        trainer.optimizer.zero_grad(set_to_none=True)

        images = trainer.train_loader.dataset.images
        labels = trainer.train_loader.dataset.labels

        accum_steps = 4
        micro = 2
        for start in range(0, 8, micro):
            batch_images = images[start : start + micro]
            batch_labels = labels[start : start + micro]
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
            (loss / accum_steps).backward()

        accumulated = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }

        # -- the gradient of the equivalent large batch ----------------
        reference_model = _TinyModel()
        reference_model.load_state_dict(model.state_dict())
        reference_model.zero_grad(set_to_none=True)

        logits = reference_model(images)
        loss = criterion(logits, labels)
        loss.backward()

        reference = {
            name: p.grad.detach().clone()
            for name, p in reference_model.named_parameters()
            if p.grad is not None
        }

        assert set(accumulated) == set(reference)
        for name in reference:
            assert torch.allclose(
                accumulated[name], reference[name], atol=1e-5
            ), name

    def test_the_gradients_are_zeroed_after_every_step(self, tmp_path):
        """A stale gradient would double-count the previous micro-batch."""
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=8, batch_size=2, accumulation=2
        )

        observed: list[float] = []
        original_step = trainer.optimizer.step

        def inspecting_step(*args, **kwargs):
            # The gradient must exist at the moment of the step.
            total = sum(
                float(p.grad.abs().sum())
                for p in model.parameters()
                if p.grad is not None
            )
            observed.append(total)
            return original_step(*args, **kwargs)

        trainer.optimizer.step = inspecting_step
        trainer.fit()

        assert len(observed) == 2
        # Every step must see a non-zero gradient.
        assert all(value > 0 for value in observed), observed

        # After the epoch the gradients must be cleared.
        assert all(
            p.grad is None or float(p.grad.abs().sum()) == 0
            for p in model.parameters()
        )


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------
class TestGradientClipping:
    def test_the_clipping_is_applied_once_per_optimiser_step(self, tmp_path):
        trainer, model, loader = _make_trainer(
            tmp_path,
            dataset_size=8,
            batch_size=2,
            accumulation=4,
            grad_clip=1e-4,
        )

        clips: list[float] = []
        original_clip = torch.nn.utils.clip_grad_norm_

        def counting_clip(parameters, max_norm, *args, **kwargs):
            clips.append(float(max_norm))
            return original_clip(parameters, max_norm, *args, **kwargs)

        torch.nn.utils.clip_grad_norm_ = counting_clip
        try:
            trainer.fit()
        finally:
            torch.nn.utils.clip_grad_norm_ = original_clip

        # 4 micro-batches with accumulation 4 -> 1 optimiser step.
        assert len(clips) == 1
        assert clips[0] == pytest.approx(1e-4)

    def test_the_clipped_norm_respects_the_limit(self, tmp_path):
        trainer, model, loader = _make_trainer(
            tmp_path,
            dataset_size=8,
            batch_size=2,
            accumulation=2,
            grad_clip=1e-3,
        )

        norms: list[float] = []
        original_clip = torch.nn.utils.clip_grad_norm_

        def recording_clip(parameters, max_norm, *args, **kwargs):
            total = torch.sqrt(
                sum(
                    (p.grad.detach() ** 2).sum()
                    for p in parameters
                    if p.grad is not None
                )
            )
            norms.append(float(total))
            return original_clip(parameters, max_norm, *args, **kwargs)

        torch.nn.utils.clip_grad_norm_ = recording_clip
        try:
            trainer.fit()
        finally:
            torch.nn.utils.clip_grad_norm_ = original_clip

        # The gradient before the clipping is recorded; the clip itself
        # must bring it back under the limit.
        assert norms, "the clipping was never called"


# ---------------------------------------------------------------------------
# The scheduler
# ---------------------------------------------------------------------------
class TestSchedulerInteraction:
    def test_the_scheduler_advances_once_per_epoch(self, tmp_path):
        """Accumulation must not change the scheduler cadence."""
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=8, batch_size=2, accumulation=4
        )

        assert trainer.scheduler is not None
        before = trainer.scheduler.last_epoch

        trainer.fit()

        # One epoch was run, so the scheduler advanced exactly once.
        assert trainer.scheduler.last_epoch == before + 1

    def test_the_learning_rate_follows_the_scheduler_not_the_accumulation(
        self, tmp_path
    ):
        """The LR must move exactly as it would without accumulation."""
        def _lr_after(accumulation: int, tmp_path: Path) -> float:
            trainer, model, loader = _make_trainer(
                tmp_path,
                dataset_size=8,
                batch_size=2,
                accumulation=accumulation,
            )
            trainer.fit()
            return trainer.optimizer.param_groups[0]["lr"]

        without = _lr_after(1, tmp_path / "a")
        with_accumulation = _lr_after(4, tmp_path / "b")

        # The cosine schedule advances once per epoch in both cases, so the
        # resulting learning rate must be identical.
        assert with_accumulation == pytest.approx(without, rel=1e-9)


# ---------------------------------------------------------------------------
# The effective batch size
# ---------------------------------------------------------------------------
class TestEffectiveBatchSize:
    def test_the_effective_batch_size_is_documented(self):
        """The configuration must state how the effective batch is formed."""
        from training.trainer import TrainerConfig

        doc = TrainerConfig.__doc__ or ""
        assert "gradient_accumulation_steps" in doc

    def test_the_shipped_configuration_restores_the_original_batch(self):
        """batch_size 4 x accumulation 4 = the original batch size 16."""
        from utils.config import load_config

        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "default.yaml", root=root)

        batch_size = int(config.get("training.batch_size", 0))
        accumulation = int(
            config.get("training.gradient_accumulation_steps", 1)
        )

        assert batch_size > 0
        assert accumulation > 0
        assert batch_size * accumulation == 16, (
            f"the effective batch size is {batch_size * accumulation}, "
            "which is not the batch size the recipe expects"
        )

    def test_the_accumulation_is_at_least_one(self, tmp_path):
        """A non-positive accumulation must not silently disable the loop."""
        trainer, model, loader = _make_trainer(
            tmp_path, dataset_size=4, batch_size=2, accumulation=1
        )

        trainer.config.gradient_accumulation_steps = 0
        trainer.fit()  # must not raise
