"""Regression tests for the pretrained EfficientNetV2 weight loading.

The failure these tests guard against is subtle and silent: when
``huggingface_hub`` is too new for the installed ``timm``, timm's entire
Hugging Face support switches off and ``pretrained=True`` degrades to random
initialisation.  A run then looks successful while producing meaningless
numbers.

These tests therefore assert three things:

* the environment can actually load the ImageNet checkpoint,
* a backbone that claims to be pretrained really carries the checkpoint,
* a broken environment raises a clear error instead of degrading silently.

The tests that need the real checkpoint are marked with ``network`` and can
be skipped with ``-m "not network"``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.efficientnetv2 import (
    BackboneConfig,
    EfficientNetV2Backbone,
    PretrainedWeightsError,
)


# ---------------------------------------------------------------------------
# Environment compatibility
# ---------------------------------------------------------------------------
class TestHuggingFaceCompatibility:
    def test_timm_hugging_face_support_is_enabled(self):
        """timm must be able to reach the Hugging Face hub.

        timm imports a set of names from ``huggingface_hub`` inside a
        ``try/except ImportError``.  ``huggingface_hub`` 2.x removed
        ``repo_type_and_id_from_hf_id``, so the import fails and timm sets
        ``_has_hf_hub = False`` - which is what disables the pretrained
        download while looking like a missing package.
        """
        import timm.models._hub as timm_hub

        assert timm_hub._has_hf_hub is True, (
            "timm's Hugging Face support is disabled. timm 1.0.9 needs "
            "huggingface_hub < 1.0 because huggingface_hub 2.x removed "
            "`repo_type_and_id_from_hf_id`. Fix with: "
            'pip install "huggingface_hub<1.0"'
        )
        assert timm_hub.has_hf_hub() is True

    def test_required_huggingface_hub_symbols_exist(self):
        """The exact names timm 1.0.9 imports must be importable."""
        import huggingface_hub

        for name in (
            "create_repo",
            "get_hf_file_metadata",
            "hf_hub_download",
            "hf_hub_url",
            "repo_type_and_id_from_hf_id",
            "upload_folder",
        ):
            assert hasattr(huggingface_hub, name), (
                f"huggingface_hub is missing {name!r}, which timm 1.0.9 "
                f"imports. Installed version: {huggingface_hub.__version__}"
            )


# ---------------------------------------------------------------------------
# The failure mode: a broken environment must raise, not degrade
# ---------------------------------------------------------------------------
class TestPretrainedFailureIsLoud:
    def test_broken_hub_raises_instead_of_random_fallback(self, monkeypatch):
        """With timm's hub support off, the backbone must raise."""
        import timm.models._hub as timm_hub

        monkeypatch.setattr(timm_hub, "_has_hf_hub", False)

        with pytest.raises(PretrainedWeightsError) as excinfo:
            EfficientNetV2Backbone(BackboneConfig(pretrained=True))

        message = str(excinfo.value)
        assert "pretrained" in message.lower()
        # The message must be actionable, not a bare "package not installed".
        assert "pip install" in message
        assert "huggingface_hub" in message

    def test_error_points_at_the_huggingface_hub_version_conflict(
        self, monkeypatch
    ):
        import timm.models._hub as timm_hub

        monkeypatch.setattr(timm_hub, "_has_hf_hub", False)

        with pytest.raises(PretrainedWeightsError) as excinfo:
            EfficientNetV2Backbone(BackboneConfig(pretrained=True))

        assert "huggingface_hub<1.0" in str(excinfo.value)

    def test_from_scratch_is_still_possible(self, monkeypatch):
        """``pretrained=False`` must keep working in a broken environment."""
        import timm.models._hub as timm_hub

        monkeypatch.setattr(timm_hub, "_has_hf_hub", False)

        backbone = EfficientNetV2Backbone(
            BackboneConfig(pretrained=False, drop_path_rate=0.0)
        )
        assert backbone.pretrained is False
        assert backbone.weight_fingerprint


# ---------------------------------------------------------------------------
# The happy path: the ImageNet weights are really loaded
# ---------------------------------------------------------------------------
@pytest.mark.network
class TestPretrainedWeightsAreLoaded:
    def test_pretrained_backbone_builds(self):
        backbone = EfficientNetV2Backbone(BackboneConfig(pretrained=True))

        assert backbone.pretrained is True
        assert backbone.model_name
        assert backbone.pretrained_source
        assert backbone.weight_fingerprint

    def test_pretrained_differs_from_random_initialisation(self):
        pretrained = EfficientNetV2Backbone(BackboneConfig(pretrained=True))
        scratch = EfficientNetV2Backbone(
            BackboneConfig(pretrained=False, drop_path_rate=0.0)
        )

        assert pretrained.weight_fingerprint != scratch.weight_fingerprint

    def test_pretrained_weights_are_deterministic(self):
        """The same checkpoint must always give the same fingerprint."""
        first = EfficientNetV2Backbone(BackboneConfig(pretrained=True))
        second = EfficientNetV2Backbone(BackboneConfig(pretrained=True))

        assert first.weight_fingerprint == second.weight_fingerprint

    def test_backbone_drops_the_imagenet_classifier(self):
        """The 1000-class ImageNet head must not survive into the model."""
        backbone = EfficientNetV2Backbone(BackboneConfig(pretrained=True))

        classifier = backbone.model.get_classifier()
        assert classifier.__class__.__name__ == "Identity"

    def test_pretrained_backbone_forward_works(self):
        backbone = EfficientNetV2Backbone(BackboneConfig(pretrained=True))
        features = backbone.forward_features(torch.randn(2, 3, 224, 224))

        assert features.shape == (2, backbone.feature_dim)


# ---------------------------------------------------------------------------
# The baseline model: exactly 7 classes, fresh head
# ---------------------------------------------------------------------------
@pytest.mark.network
class TestBaselineModelHead:
    def _model(self):
        from training.train_baseline import BaselineModel
        from utils.config import load_config

        root = __import__("pathlib").Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "default.yaml", root=root)
        return BaselineModel(config, num_classes=7), config

    def test_model_has_exactly_seven_output_classes(self):
        model, _ = self._model()

        output_layer = model.head.output
        assert isinstance(output_layer, nn.Linear)
        assert output_layer.out_features == 7

    def test_head_is_freshly_initialised(self):
        """The 7-class head must not be the ImageNet classifier."""
        model, _ = self._model()

        weight = model.head.output.weight.detach()
        assert torch.isfinite(weight).all()
        assert float(weight.abs().sum()) > 0
        assert float(weight.std()) > 0

    def test_head_consumes_the_backbone_features(self):
        model, _ = self._model()

        linears = [m for m in model.head.modules() if isinstance(m, nn.Linear)]
        assert linears[0].in_features == model.backbone.feature_dim
        assert model.head.output.in_features == linears[-2].out_features

    def test_backbone_reports_the_pretrained_provenance(self):
        model, _ = self._model()

        assert model.backbone.pretrained is True
        assert model.backbone.pretrained_source
        assert model.backbone.weight_fingerprint
