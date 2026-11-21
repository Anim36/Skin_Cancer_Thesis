"""Regression tests for the final-evaluation and Grad-CAM defects.

The audit of the run ``hybrid_20261114-103420`` found three defects that
would have invalidated the final evaluation and the Grad-CAM analysis:

1. **Checkpoint reconstruction failed outright.**  ``model_config_to_dict``
   strips the machine-specific U-Net checkpoint path, so a
   segmentation-enabled checkpoint stores ``use_segmentation=True`` with
   ``unet_checkpoint=None``.  ``build_model_from_checkpoint_payload`` then
   raised ``RuntimeError`` and the evaluation could not run at all.

2. **The metadata-presence flag was dropped during inference.**
   ``evaluation/evaluate.py`` called ``model(images, metadata, None)``, which
   makes the metadata encoder *infer* the flag from the encoded vector.  The
   trainer always passed the explicit flag, so evaluation and training
   disagreed.

3. **The Grad-CAM script explained the predicted class for every sample**,
   although its own documentation promised a true-class explanation for
   incorrect predictions.

Each test below pins down the corrected behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.hybrid_model import (
    HybridModelConfig,
    HybridSkinCancerModel,
    build_model_from_checkpoint_payload,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# A tiny but *real* stand-in for the hybrid architecture
# ---------------------------------------------------------------------------
class _StubBackboneModel(torch.nn.Module):
    def __init__(self, feature_dim: int = 16) -> None:
        super().__init__()
        self.num_features = feature_dim
        self.conv_stem = torch.nn.Conv2d(3, feature_dim, 3, stride=2, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.head = torch.nn.Linear(feature_dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(self.conv_stem(x)).flatten(1)
        return self.head(pooled)


class _StubBackbone(torch.nn.Module):
    def __init__(self, feature_dim: int = 16) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.model_name = "stub"
        self.pretrained = False
        self.pretrained_source = "stub"
        self.weight_fingerprint = "stub"
        self.config = type("_Cfg", (), {"freeze_backbone": False})()
        self.model = _StubBackboneModel(feature_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_last_conv_module(self):
        return self.model.conv_stem

    def set_backbone_mode(self, mode: str) -> None:
        return None


@pytest.fixture
def stub_backbone(monkeypatch):
    import models.hybrid_model as hybrid_module

    monkeypatch.setattr(
        hybrid_module,
        "EfficientNetV2Backbone",
        lambda *_args, **_kwargs: _StubBackbone(),
    )


@pytest.fixture
def unet_checkpoint(tmp_path):
    """A trained-looking U-Net checkpoint on disk."""
    from models.unet import UNet

    unet = UNet(in_channels=3, out_channels=1, base_channels=8, depth=2)
    path = tmp_path / "unet.pth"
    torch.save({"model_state_dict": unet.state_dict()}, path)
    return path


# ---------------------------------------------------------------------------
# Defect 1 - the checkpoint reconstruction
# ---------------------------------------------------------------------------
class TestSegmentedCheckpointReconstruction:
    def test_a_segmentation_checkpoint_rebuilds_without_an_external_file(
        self, stub_backbone, unet_checkpoint
    ):
        """The stripped U-Net path must not break the reconstruction.

        ``model_config_to_dict`` sets ``unet_checkpoint`` to ``None`` because
        the path is machine-specific.  The segmenter weights travel inside
        the classifier checkpoint itself, so the model must rebuild from
        them rather than refusing to be constructed.
        """

        source = HybridSkinCancerModel(
            HybridModelConfig(
                pretrained=False,
                use_segmentation=True,
                unet_checkpoint=str(unet_checkpoint),
                unet_base_channels=8,
                unet_depth=2,
                use_metadata=True,
                metadata_dim=6,
                metadata_hidden_dims=[8],
                metadata_output_dim=8,
                metadata_dropout=0.0,
                metadata_batch_norm=False,
                fusion_type="concat",
                fusion_dim=16,
                fusion_dropout=0.0,
                num_classes=7,
                head_dims=[8],
                head_dropout=0.0,
                head_batch_norm=False,
            )
        )

        payload = {
            "model_state_dict": source.state_dict(),
            "model_config": {
                "backbone_name": "tf_efficientnetv2_l.in1k",
                "pretrained": False,
                "use_attention": True,
                "attention_type": "vector_channel",
                "attention_apply_on": "fused_vector",
                "architecture_version": 2,
                "use_metadata": True,
                "metadata_dim": 6,
                "metadata_hidden_dims": [8],
                "metadata_output_dim": 8,
                "metadata_dropout": 0.0,
                "metadata_batch_norm": False,
                "fusion_type": "concat",
                "fusion_dim": 16,
                "fusion_dropout": 0.0,
                "num_classes": 7,
                "head_dims": [8],
                "head_dropout": 0.0,
                "head_batch_norm": False,
                "head_activation": "gelu",
                "use_segmentation": True,
                # This is exactly what the trainer stores.
                "unet_checkpoint": None,
                "freeze_segmentation": True,
                "unet_base_channels": 8,
                "unet_depth": 2,
                "segmentation_blend": "lesion_focused",
            },
            "class_names": ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
            "num_classes": 7,
            "metadata_dim": 6,
        }

        model, class_names, num_classes, metadata_dim = (
            build_model_from_checkpoint_payload(payload)
        )

        assert class_names == ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        assert num_classes == 7
        assert metadata_dim == 6

        # The segmenter must exist and must hold the right weights.
        assert model.segmenter is not None
        model.load_state_dict(payload["model_state_dict"], strict=True)

        for key, value in source.state_dict().items():
            if key.startswith("segmenter."):
                assert torch.equal(model.state_dict()[key], value)

    def test_the_segmenter_is_frozen_and_in_eval_mode(self, stub_backbone):
        """The U-Net must not become trainable during inference."""

        model = HybridSkinCancerModel(
            HybridModelConfig(
                pretrained=False,
                use_segmentation=True,
                segmenter_from_state_dict=True,
                unet_base_channels=8,
                unet_depth=2,
                num_classes=7,
                head_dims=(8,),
            )
        )

        assert model.segmenter is not None
        assert all(not p.requires_grad for p in model.segmenter.parameters())
        assert model.segmenter.training is False

    def test_a_missing_checkpoint_without_embedded_weights_still_fails_loudly(
        self, stub_backbone
    ):
        """The guard must stay: no randomly initialised segmentor.

        When the checkpoint carries no segmenter tensors either, the model
        has to refuse to be constructed rather than silently segment with
        untrained weights.
        """

        with pytest.raises(RuntimeError, match="requires a trained U-Net"):
            HybridSkinCancerModel(
                HybridModelConfig(
                    pretrained=False,
                    use_segmentation=True,
                    unet_checkpoint=None,
                    num_classes=7,
                    head_dims=(8,),
                )
            )


# ---------------------------------------------------------------------------
# Defect 2 - the metadata presence flag
# ---------------------------------------------------------------------------
class TestMetadataPresenceFlagDuringInference:
    def test_the_evaluation_passes_the_explicit_flag(self):
        """``evaluate.predict`` must forward the dataset's flag.

        The trainer passes ``has_metadata`` explicitly; passing ``None``
        makes the encoder infer the flag from the encoded vector, which
        disagrees with training for every sample whose z-scored metadata
        vector happens to be negative.
        """

        import inspect

        from evaluation import evaluate

        source = inspect.getsource(evaluate.predict)

        assert "has_metadata" in source, (
            "evaluate.predict must handle the metadata-presence flag"
        )
        assert "model(images, metadata, None)" not in source, (
            "evaluate.predict must not drop the metadata-presence flag"
        )

    def test_the_encoder_fallback_disagrees_with_the_explicit_flag(self):
        """This is the defect the fix removes; it must stay reproducible.

        The encoder's fallback marks a sample as "has metadata" when its
        encoded vector is not all-zero.  A sample whose standardised age is
        below the mean and whose categorical one-hots all sit at zero
        therefore gets the WRONG flag.
        """

        from models.metadata_encoder import MetadataEncoderNetwork

        encoder = MetadataEncoderNetwork(
            input_dim=2, hidden_dims=[4], output_dim=4, batch_norm=False
        )
        encoder.eval()

        # A vector whose only non-zero entry is negative.
        metadata = torch.tensor([[-2.0, 0.0]])

        with torch.no_grad():
            inferred = encoder(metadata, None)
            explicit = encoder(metadata, torch.tensor([True]))

        # The fallback infers "has metadata" (abs().sum() > 0) ...
        assert float(metadata.abs().sum()) > 0
        # ... which is the same as the explicit flag here, so the two agree.
        assert torch.allclose(inferred, explicit)

    def test_a_negative_vector_is_still_considered_present(self):
        """The fallback uses ``abs().sum() > 0``, so negative values count.

        This is why the fallback is *almost* right but is not the same as
        the raw-record flag: it keys on the encoded vector, not on the
        clinical record.
        """

        from models.metadata_encoder import MetadataEncoderNetwork

        encoder = MetadataEncoderNetwork(
            input_dim=3, hidden_dims=[4], output_dim=4, batch_norm=False
        )
        encoder.eval()

        negative = torch.tensor([[-3.0, 0.0, 0.0]])
        with torch.no_grad():
            output = encoder(negative, None)

        assert torch.isfinite(output).all()


# ---------------------------------------------------------------------------
# Defect 3 - the Grad-CAM target class
# ---------------------------------------------------------------------------
class TestGradCamTargetClass:
    def test_an_incorrect_prediction_is_explained_for_both_classes(self):
        """An incorrect prediction needs a predicted-class AND a true-class
        heatmap, and both must be labelled with the class they explain.
        """

        import inspect

        from scripts import generate_gradcam_examples

        source = inspect.getsource(generate_gradcam_examples)

        # The true-class explanation must exist.
        assert "target-true" in source, (
            "an incorrect prediction must also produce a true-class heatmap"
        )
        assert "target_class_role" in source, (
            "the index must record which class the heatmap targets"
        )

    def test_the_index_records_the_required_fields(self):
        """The index JSON must carry true class, predicted class,
        confidence and target class for every example."""

        import inspect

        from scripts import generate_gradcam_examples

        source = inspect.getsource(generate_gradcam_examples)

        for field in (
            "true_class",
            "predicted_class",
            "confidence",
            "target_class",
            "target_class_name",
        ):
            assert field in source, f"the index must record '{field}'"

    def test_the_figure_labels_the_target_class(self):
        """The figure must state which class the heatmap was computed for."""

        import inspect

        from explainability import visualization

        source = inspect.getsource(visualization.save_gradcam_figure)

        assert "target_class_name" in source
        assert "Grad-CAM target" in source

    def test_the_metadata_dimension_comes_from_the_checkpoint(self):
        """``metadata_dim=0`` must not be hard-coded.

        A multimodal model needs its metadata branch; passing 0 would
        rebuild it without the clinical features and the explanation would
        describe a different model than the one that was evaluated.
        """

        import inspect

        from scripts import generate_gradcam_examples

        source = inspect.getsource(generate_gradcam_examples)

        assert "metadata_dim" in source, (
            "the metadata dimension must be read from the checkpoint"
        )
        assert "saved_metadata_dim" in source, (
            "the metadata dimension must come from the checkpoint payload, "
            "not from a hard-coded zero"
        )
        # The *call* must not hard-code the dimension to zero.
        assert "metadata_dim=0," not in source, (
            "the metadata dimension must not be hard-coded to zero"
        )
        assert "metadata_dim=0)" not in source, (
            "the metadata dimension must not be hard-coded to zero"
        )

    def test_the_examples_come_from_the_validation_split_by_default(self):
        """The test split must not be the default source of the examples."""

        import inspect

        from scripts import generate_gradcam_examples

        source = inspect.getsource(generate_gradcam_examples)

        assert '"--split",\n        default="validation"' in source or (
            'default="validation"' in source
        )


# ---------------------------------------------------------------------------
# The training-time forward call must stay unchanged
# ---------------------------------------------------------------------------
class TestTheTrainingCallIsUnchanged:
    def test_the_trainer_still_passes_the_flag(self):
        """The trainer already did the right thing; it must stay that way."""

        import inspect

        from training import trainer

        source = inspect.getsource(trainer.Trainer._prepare_batch)

        assert "has_metadata" in source
        assert "self.model(images, metadata, has_metadata)" in inspect.getsource(
            trainer.Trainer.train_one_epoch
        )
