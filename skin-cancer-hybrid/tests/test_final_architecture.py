"""Tests for the final (Pre-Defence) architecture.

Covers the Phase 3 requirements that can be verified without training:

* the 1-D feature/channel attention runs on the concatenated vector,
* the gradients reach the attention module *and* the upstream branches
  (the image backbone and the metadata encoder),
* the classifier produces seven logits and the softmax sums to one,
* the canonical class order is the documented one,
* the Grad-CAM explanation targets a real convolutional layer of the
  EfficientNetV2-L backbone and produces a class-specific heatmap,
* the end-to-end inference path works.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.label_mapping import UNIFIED_CLASSES
from models.attention import CBAM, VectorChannelAttention, build_attention
from models.hybrid_model import HybridModelConfig, HybridSkinCancerModel

ROOT = Path(__file__).resolve().parents[1]


class _StubBackboneModel(torch.nn.Module):
    """A tiny conv trunk that mimics the timm feature interface."""

    def __init__(self, feature_dim: int = 32) -> None:
        super().__init__()
        self.num_features = feature_dim
        self.conv_stem = torch.nn.Conv2d(
            3, feature_dim, kernel_size=3, stride=2, padding=1
        )
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.head = torch.nn.Linear(feature_dim, feature_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_stem(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(self.forward_features(x)).flatten(1)
        return self.head(pooled)


class _StubBackbone(torch.nn.Module):
    def __init__(self, feature_dim: int = 32) -> None:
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
def decision_a_model(monkeypatch):
    """The decision-A architecture: concat fusion, then 1-D attention."""
    import models.hybrid_model as hybrid_module

    monkeypatch.setattr(
        hybrid_module,
        "EfficientNetV2Backbone",
        lambda *_args, **_kwargs: _StubBackbone(),
    )
    return HybridSkinCancerModel(
        HybridModelConfig(
            pretrained=False,
            use_attention=True,
            attention_type="vector_channel",
            attention_apply_on="fused_vector",
            use_metadata=True,
            metadata_dim=8,
            fusion_type="concat",
            fusion_dim=32,
            num_classes=7,
            head_dims=(16,),
        )
    )


# ---------------------------------------------------------------------------
# The 1-D feature / channel attention
# ---------------------------------------------------------------------------
class TestVectorChannelAttention:
    def test_it_operates_on_a_one_dimensional_vector(self):
        attention = VectorChannelAttention(channels=64)

        out = attention(torch.randn(4, 64))

        assert out.shape == (4, 64)

    def test_it_rejects_a_spatial_feature_map(self):
        """A 4-D map must be rejected, not silently mis-handled."""
        attention = VectorChannelAttention(channels=64)

        with pytest.raises(ValueError):
            attention(torch.randn(4, 64, 7, 7))

    def test_the_original_cbam_is_preserved(self):
        """The 2-D CBAM must still exist and still work on a feature map."""
        cbam = CBAM(channels=64)

        out = cbam(torch.randn(2, 64, 8, 8))

        assert out.shape == (2, 64, 8, 8)

    def test_the_factory_builds_both_families(self):
        vector = build_attention(64, attention_type="vector_channel")
        cbam = build_attention(64, attention_type="cbam")

        assert isinstance(vector, VectorChannelAttention)
        assert isinstance(cbam, CBAM)

    def test_the_attention_weights_are_in_the_unit_interval(self):
        attention = VectorChannelAttention(channels=32)

        _out, weights = attention(torch.randn(4, 32), return_weights=True)

        assert weights.shape == (4, 32)
        assert torch.all(weights >= 0) and torch.all(weights <= 1)


# ---------------------------------------------------------------------------
# The gradient flow
# ---------------------------------------------------------------------------
class TestAttentionGradientPropagation:
    def test_the_gradient_reaches_the_attention_module(self, decision_a_model):
        model = decision_a_model
        model.eval()

        images = torch.randn(2, 3, 224, 224)
        metadata = torch.randn(2, 8)
        has_metadata = torch.ones(2, dtype=torch.bool)

        logits = model(images, metadata, has_metadata)
        logits.sum().backward()

        attention = model.attention
        assert attention is not None

        gradients = [
            p.grad for p in attention.parameters() if p.grad is not None
        ]
        assert gradients, "no gradient reached the attention module"
        assert any(float(g.abs().sum()) > 0 for g in gradients)

    def test_the_gradient_reaches_the_image_branch(self, decision_a_model):
        model = decision_a_model
        model.eval()

        logits = model(
            torch.randn(2, 3, 224, 224),
            torch.randn(2, 8),
            torch.ones(2, dtype=torch.bool),
        )
        logits.sum().backward()

        backbone_gradients = [
            p.grad
            for p in model.backbone.parameters()
            if p.grad is not None
        ]
        assert backbone_gradients, "no gradient reached the backbone"
        assert any(float(g.abs().sum()) > 0 for g in backbone_gradients)

    def test_the_gradient_reaches_the_metadata_branch(self, decision_a_model):
        model = decision_a_model
        model.eval()

        logits = model(
            torch.randn(2, 3, 224, 224),
            torch.randn(2, 8),
            torch.ones(2, dtype=torch.bool),
        )
        logits.sum().backward()

        metadata_gradients = [
            p.grad
            for p in model.metadata_encoder.parameters()
            if p.grad is not None
        ]
        assert metadata_gradients, "no gradient reached the metadata encoder"
        assert any(float(g.abs().sum()) > 0 for g in metadata_gradients)

    def test_the_attention_is_applied_to_the_concatenated_vector(
        self, decision_a_model
    ):
        """The attention must see image_dim + metadata_dim dimensions."""
        model = decision_a_model

        assert isinstance(model.attention, VectorChannelAttention)
        assert model.attention.channels == (
            model.feature_dim + model.metadata_feature_dim
        )
        assert model.attention_after_fusion is True


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------
class TestTheClassifier:
    def test_it_produces_seven_logits(self, decision_a_model):
        model = decision_a_model
        model.eval()

        with torch.no_grad():
            logits = model(
                torch.randn(3, 3, 224, 224),
                torch.randn(3, 8),
                torch.ones(3, dtype=torch.bool),
            )

        assert logits.shape == (3, 7)

    def test_the_softmax_probabilities_sum_to_one(self, decision_a_model):
        model = decision_a_model
        model.eval()

        with torch.no_grad():
            logits = model(
                torch.randn(3, 3, 224, 224),
                torch.randn(3, 8),
                torch.ones(3, dtype=torch.bool),
            )
            probabilities = torch.softmax(logits, dim=1)

        assert torch.allclose(
            probabilities.sum(dim=1), torch.ones(3), atol=1e-5
        )
        assert torch.all(probabilities >= 0)

    def test_the_canonical_class_order_is_the_documented_one(self):
        """MEL, NV, BCC, AKIEC, BKL, DF, VASC."""
        assert UNIFIED_CLASSES == [
            "MEL",
            "NV",
            "BCC",
            "AKIEC",
            "BKL",
            "DF",
            "VASC",
        ]

    def test_the_model_configuration_declares_seven_classes(
        self, decision_a_model
    ):
        assert decision_a_model.config.num_classes == 7


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
class TestGradCam:
    def test_the_target_layer_is_a_convolutional_layer(self):
        from explainability.gradcam import resolve_target_layer

        class _ConvNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 8, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(8, 16, 3, padding=1),
                )

            def forward(self, x):
                return self.features(x)

        layer, name = resolve_target_layer(_ConvNet(), ())

        assert isinstance(layer, torch.nn.Conv2d)
        assert name

    def test_the_model_exposes_a_convolutional_grad_cam_target(
        self, decision_a_model
    ):
        target = decision_a_model.gradcam_target_layer()

        assert target is not None
        # A 1-D attention cannot produce a spatial heatmap, so the target
        # must be a convolutional layer of the backbone.
        assert isinstance(target, torch.nn.Conv2d)

    def test_the_heatmaps_are_class_specific(self, decision_a_model):
        """Two different target classes must yield different heatmaps."""
        from explainability.gradcam import GradCAM

        model = decision_a_model
        model.eval()

        explainer = GradCAM(model, target_layer=model.gradcam_target_layer())

        images = torch.randn(1, 3, 224, 224)
        metadata = torch.randn(1, 8)
        has_metadata = torch.ones(1, dtype=torch.bool)

        heatmaps_a, _overlays_a, _p = explainer(
            images, metadata, has_metadata, target_classes=[0]
        )
        heatmaps_b, _overlays_b, _p = explainer(
            images, metadata, has_metadata, target_classes=[3]
        )

        explainer.remove_hooks()

        assert heatmaps_a.shape == (1, 224, 224)
        assert not np.allclose(heatmaps_a, heatmaps_b), (
            "the heatmap does not depend on the explained class"
        )

    def test_the_overlay_has_the_image_shape(self, decision_a_model):
        from explainability.gradcam import GradCAM

        model = decision_a_model
        model.eval()

        explainer = GradCAM(model, target_layer=model.gradcam_target_layer())

        images = torch.randn(1, 3, 224, 224)
        heatmaps, overlays, probabilities = explainer(
            images, torch.randn(1, 8), torch.ones(1, dtype=torch.bool)
        )

        explainer.remove_hooks()

        assert heatmaps.shape == (1, 224, 224)
        assert overlays.shape == (1, 224, 224, 3)
        assert probabilities.shape == (1, 7)

    def test_the_heatmap_is_normalised(self, decision_a_model):
        from explainability.gradcam import GradCAM

        model = decision_a_model
        model.eval()

        explainer = GradCAM(model, target_layer=model.gradcam_target_layer())

        heatmaps, _overlays, _p = explainer(
            torch.randn(1, 3, 224, 224),
            torch.randn(1, 8),
            torch.ones(1, dtype=torch.bool),
        )

        explainer.remove_hooks()

        assert float(heatmaps.min()) >= 0.0
        assert float(heatmaps.max()) <= 1.0

    def test_the_gradient_reaches_the_target_layer(self, decision_a_model):
        """The Grad-CAM mechanism must have a real gradient to work with."""
        from explainability.gradcam import GradCAM

        model = decision_a_model
        model.eval()

        explainer = GradCAM(model, target_layer=model.gradcam_target_layer())

        images = torch.randn(1, 3, 224, 224)
        explainer(
            images, torch.randn(1, 8), torch.ones(1, dtype=torch.bool)
        )

        assert explainer._gradients is not None
        assert float(explainer._gradients.abs().sum()) > 0

        explainer.remove_hooks()


# ---------------------------------------------------------------------------
# The end-to-end inference path
# ---------------------------------------------------------------------------
class TestEndToEndInference:
    def test_the_model_handles_a_record_without_metadata(self, decision_a_model):
        model = decision_a_model
        model.eval()

        with torch.no_grad():
            logits = model(
                torch.randn(1, 3, 224, 224),
                torch.zeros(1, 8),
                torch.zeros(1, dtype=torch.bool),
            )

        assert logits.shape == (1, 7)
        assert torch.isfinite(logits).all()

    def test_the_model_handles_the_metadata_branch_disabled(
        self, monkeypatch
    ):
        import models.hybrid_model as hybrid_module

        monkeypatch.setattr(
            hybrid_module,
            "EfficientNetV2Backbone",
            lambda *_args, **_kwargs: _StubBackbone(),
        )
        model = HybridSkinCancerModel(
            HybridModelConfig(
                pretrained=False,
                use_attention=True,
                attention_type="vector_channel",
                attention_apply_on="fused_vector",
                use_metadata=False,
                metadata_dim=0,
                fusion_type="concat",
                fusion_dim=32,
                num_classes=7,
                head_dims=(16,),
            )
        )
        model.eval()

        with torch.no_grad():
            logits = model(torch.randn(2, 3, 224, 224))

        assert logits.shape == (2, 7)

    def test_the_preprocessing_produces_the_expected_tensor_shape(self):
        """The model input must be (3, 224, 224)."""
        from data.preprocessing import PreprocessConfig, PreprocessingPipeline

        pipeline = PreprocessingPipeline(
            PreprocessConfig(image_size=224, denoise=False)
        )

        image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        array = pipeline(image)

        # The pipeline returns a normalised HWC array; the dataset turns it
        # into the CHW tensor the model consumes.
        assert array.shape == (224, 224, 3)
        assert array.dtype == np.float32

        tensor = torch.from_numpy(array).permute(2, 0, 1)
        assert tensor.shape == (3, 224, 224)
