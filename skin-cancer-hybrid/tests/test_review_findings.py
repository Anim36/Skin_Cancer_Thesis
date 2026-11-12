"""Regression tests for the Option C review findings.

Each test maps to one numbered finding from the review report.  The tests
are written so that a regression fails loudly rather than silently changing
the behaviour of the model.

Finding map
-----------
B1  the Grad-CAM example script imports and matches the real APIs
B2  the metadata alias mechanism maps source columns onto canonical fields
B3  EfficientNetV2-L is mandatory and never silently replaced by -S
B4  every advertised fusion mode runs end to end
I1  the trainer configuration has no duplicate field declaration
I2  the metadata join module has no duplicated import
I3  the missing-annotation warning is emitted exactly once
I4  the split-frame comment is not duplicated
I5  ``segmentation_blend`` actually controls the blend behaviour
I6  ``architecture_version`` is meaningful, not decorative
I7  the special location states are not ordinary anatomical categories
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from data.metadata import (
    MISSING_TOKEN,
    UNKNOWN_TOKEN,
    UNMAPPED_TOKEN,
    MetadataConfig,
    MetadataEncoder,
    encode_metadata_row,
    normalise_field_aliases,
)
from models.hybrid_model import HybridModelConfig, HybridSkinCancerModel

ROOT = Path(__file__).resolve().parents[1]


class _StubBackboneModel(torch.nn.Module):
    """A tiny conv trunk that mimics the timm feature interface.

    ``forward_features`` returns the 4-D spatial map (the legacy CBAM path
    needs it) and ``forward`` returns the pooled vector.
    """

    def __init__(self, feature_dim: int = 32) -> None:
        super().__init__()
        self.num_features = feature_dim
        # The channel count matches the feature dimension, so the legacy
        # pre-fusion CBAM (which is built on ``feature_dim`` channels)
        # receives a feature map of the right width.
        self.conv_stem = torch.nn.Conv2d(
            3, feature_dim, kernel_size=3, stride=2, padding=1
        )
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.head = torch.nn.Linear(feature_dim, feature_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_stem(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        pooled = self.pool(features).flatten(1)
        return self.head(pooled)


class _StubBackbone(torch.nn.Module):
    """A tiny stand-in for the EfficientNetV2-L backbone.

    The structural tests in this module are about the *plumbing* - the
    fusion, the attention position, the configuration validation - and none
    of them depends on the real 117M-parameter backbone.  Building it for
    every test would make the suite needlessly slow, so the stub provides
    the same interface: a pooled feature vector of ``feature_dim``
    dimensions and a last convolutional module for the Grad-CAM target.

    The backbone identity itself is verified separately, against the real
    ``timm`` model, in ``TestEfficientNetV2LIsMandatory``.
    """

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
def light_model(monkeypatch):
    """Return a factory for small hybrid models with a stubbed backbone."""
    import models.hybrid_model as hybrid_module

    def _factory(**overrides) -> HybridSkinCancerModel:
        monkeypatch.setattr(
            hybrid_module,
            "EfficientNetV2Backbone",
            lambda *_args, **_kwargs: _StubBackbone(),
        )
        settings = dict(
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
        settings.update(overrides)
        return HybridSkinCancerModel(HybridModelConfig(**settings))

    return _factory


# ===========================================================================
# B3 - EfficientNetV2-L is mandatory
# ===========================================================================
class TestEfficientNetV2LIsMandatory:
    def test_the_default_backbone_is_the_l_variant(self):
        from models.efficientnetv2 import (
            DEFAULT_BACKBONE_NAME,
            REQUIRED_VARIANT_TOKEN,
            BackboneConfig,
        )

        assert REQUIRED_VARIANT_TOKEN == "l"
        assert DEFAULT_BACKBONE_NAME.endswith("_l.in1k")
        assert BackboneConfig().name == DEFAULT_BACKBONE_NAME

    def test_from_config_cannot_silently_select_the_s_variant(self):
        """``from_config({})`` must not fall back to EfficientNetV2-S."""
        from models.efficientnetv2 import BackboneConfig
        from models.hybrid_model import HybridModelConfig

        assert BackboneConfig.from_config({}).name.endswith("_l.in1k")
        assert HybridModelConfig.from_config({}).backbone_name.endswith(
            "_l.in1k"
        )
        assert HybridModelConfig().backbone_name.endswith("_l.in1k")

    def test_an_l_request_never_resolves_to_an_s_model(self):
        import timm

        from models.efficientnetv2 import EfficientNetV2Backbone

        backbone = EfficientNetV2Backbone.__new__(EfficientNetV2Backbone)

        class _Config:
            name = "efficientnetv2_l"
            pretrained = True

        backbone.config = _Config()

        resolved = backbone._resolve_model_name(timm)

        assert EfficientNetV2Backbone._variant_token(resolved) == "l", (
            f"the -L request resolved to {resolved!r}, which is a different "
            "EfficientNetV2 variant"
        )

    def test_an_unspecified_size_resolves_within_the_mandated_variant(self):
        """A name with no size token must not become the smaller backbone."""
        import timm

        from models.efficientnetv2 import EfficientNetV2Backbone

        backbone = EfficientNetV2Backbone.__new__(EfficientNetV2Backbone)

        class _Config:
            name = "efficientnetv2"
            pretrained = True

        backbone.config = _Config()

        resolved = backbone._resolve_model_name(timm)

        assert EfficientNetV2Backbone._variant_token(resolved) == "l"

    def test_the_variant_guard_rejects_a_changed_scale(self):
        """The construction-time guard is the last line of defence."""
        import models.efficientnetv2 as eff
        from models.efficientnetv2 import BackboneConfig, EfficientNetV2Backbone

        original = eff.EfficientNetV2Backbone._resolve_model_name

        def _wrong(self, timm):
            return "efficientnetv2_s"

        eff.EfficientNetV2Backbone._resolve_model_name = _wrong
        try:
            with pytest.raises(ValueError, match="variant"):
                EfficientNetV2Backbone(
                    BackboneConfig(name="efficientnetv2_l", pretrained=False)
                )
        finally:
            eff.EfficientNetV2Backbone._resolve_model_name = original

    def test_the_real_backbone_identity_and_feature_dimension(self):
        """The feature dimension is verified, not assumed."""
        from models.efficientnetv2 import (
            BackboneConfig,
            EfficientNetV2Backbone,
        )

        backbone = EfficientNetV2Backbone(
            BackboneConfig(pretrained=False, drop_path_rate=0.0)
        )

        assert backbone.model_name.endswith("_l.in1k")
        assert backbone.feature_dim == 1280
        # The dimension comes from the model, not from a constant.
        assert backbone.feature_dim == int(backbone.model.num_features)

        with torch.no_grad():
            features = backbone.forward_features(torch.randn(1, 3, 224, 224))
        assert features.shape == (1, 1280)

    def test_the_backbone_parameter_count_is_the_l_variant(self):
        """A parameter-count floor distinguishes -L from -S."""
        from models.efficientnetv2 import (
            BackboneConfig,
            EfficientNetV2Backbone,
        )

        backbone = EfficientNetV2Backbone(
            BackboneConfig(pretrained=False, drop_path_rate=0.0)
        )
        parameters = sum(p.numel() for p in backbone.model.parameters())

        # EfficientNetV2-S has ~21M parameters, -L ~118M.
        assert parameters > 100_000_000, parameters


# ===========================================================================
# B2 - the metadata alias mechanism
# ===========================================================================
class TestMetadataAliases:
    def test_a_list_is_never_stringified_into_a_key(self):
        resolved = normalise_field_aliases({"age": ["age", "age_approx"]})

        assert resolved == {"age": "age", "age_approx": "age"}
        for key in resolved:
            assert not key.startswith("["), f"stringified key: {key!r}"

    def test_the_scalar_form_is_source_to_canonical(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        assert resolved == {"age_approx": "age", "age": "age"}

    def test_the_isic_age_column_maps_onto_the_canonical_age(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        encoded = encode_metadata_row(
            {"age_approx": "55", "sex": "female"},
            ["age"],
            ["sex"],
            aliases=resolved,
        )

        assert encoded["age"] == 55.0
        assert encoded["sex"] == "female"

    def test_the_ham_age_column_maps_onto_the_canonical_age(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        encoded = encode_metadata_row(
            {"age": "40", "sex": "male"},
            ["age"],
            ["sex"],
            aliases=resolved,
        )

        assert encoded["age"] == 40.0

    def test_the_canonical_column_wins_over_the_alias(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        encoded = encode_metadata_row(
            {"age": "40", "age_approx": "77"},
            ["age"],
            ["sex"],
            aliases=resolved,
        )

        assert encoded["age"] == 40.0

    def test_an_empty_canonical_value_falls_through_to_the_alias(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        encoded = encode_metadata_row(
            {"age": "", "age_approx": "77"},
            ["age"],
            ["sex"],
            aliases=resolved,
        )

        assert encoded["age"] == 77.0

    def test_a_missing_value_is_never_fabricated(self):
        resolved = normalise_field_aliases({"age_approx": "age", "age": "age"})

        encoded = encode_metadata_row(
            {"sex": "male"},
            ["age"],
            ["sex"],
            aliases=resolved,
        )

        assert np.isnan(encoded["age"])

    def test_the_alias_changes_the_encoded_vector(self):
        """The mechanism must not be dead code."""
        aliases = normalise_field_aliases({"age_approx": "age", "age": "age"})

        with_alias = MetadataEncoder(
            MetadataConfig(
                numerical=["age"],
                categorical=["sex"],
                field_aliases=aliases,
            )
        )
        with_alias.fit([{"age": "40", "sex": "male"}])

        without = MetadataEncoder(
            MetadataConfig(numerical=["age"], categorical=["sex"])
        )
        without.fit([{"age": "40", "sex": "male"}])

        record = {"age_approx": "55", "sex": "female"}

        assert not np.array_equal(
            with_alias.transform(record), without.transform(record)
        )

    def test_the_location_aliases_are_source_specific(self):
        resolved = normalise_field_aliases(
            {
                "localization": "location_ham",
                "anatom_site_general": "location_isic",
            }
        )

        assert resolved["localization"] == "location_ham"
        assert resolved["anatom_site_general"] == "location_isic"

    def test_an_invalid_alias_value_is_rejected(self):
        with pytest.raises(ValueError):
            normalise_field_aliases({"age": 42})

        with pytest.raises(ValueError):
            normalise_field_aliases({"age": {"nested": "mapping"}})

    def test_the_shipped_configuration_declares_source_to_canonical(self):
        from utils.config import load_config

        for name in ("configs/dataset.yaml", "configs/dataset_v3.yaml"):
            config = load_config(str(ROOT / name))
            metadata_config = MetadataConfig.from_config(config)

            assert metadata_config.field_aliases, name
            for source_column, canonical in metadata_config.field_aliases.items():
                assert isinstance(source_column, str)
                assert isinstance(canonical, str)
                assert not source_column.startswith("["), name
                assert not canonical.startswith("["), name

            assert metadata_config.field_aliases["age_approx"] == "age"
            assert metadata_config.field_aliases["anatom_site_general"] == (
                "location_isic"
            )


# ===========================================================================
# B4 - every advertised fusion mode runs
# ===========================================================================
class TestEveryFusionModeRuns:
    @pytest.mark.parametrize(
        "fusion_type",
        ["concat", "concat_gated", "gated", "attention"],
    )
    def test_the_mode_produces_logits(self, light_model, fusion_type):
        model = light_model(fusion_type=fusion_type)
        model.eval()

        with torch.no_grad():
            logits = model(
                torch.randn(2, 3, 224, 224),
                torch.randn(2, 8),
                torch.tensor([True, False]),
            )

        assert logits.shape == (2, 7)

    @pytest.mark.parametrize(
        "fusion_type",
        ["concat", "concat_gated", "gated", "attention"],
    )
    def test_the_mode_matches_the_reference_fusion_transform(
        self, light_model, fusion_type
    ):
        """The split path must be semantically identical to the direct one."""
        model = light_model(
            fusion_type=fusion_type, use_attention=False
        )
        model.eval()

        image_features = torch.randn(3, model.feature_dim)
        metadata_features = torch.randn(3, model.metadata_feature_dim)

        with torch.no_grad():
            direct = model.fusion(image_features, metadata_features)
            split = model.fusion.forward_from_concatenated(
                model.fusion.forward_concat(
                    image_features, metadata_features
                )
            )

        assert torch.allclose(direct, split, atol=1e-5)

    def test_an_unknown_fusion_type_is_rejected_at_construction(
        self, light_model
    ):
        with pytest.raises(ValueError, match="fusion type"):
            light_model(fusion_type="not_a_fusion_type")


# ===========================================================================
# I1 - no duplicate field declaration
# ===========================================================================
class TestTrainerConfigHasNoDuplicates:
    def test_no_field_is_declared_twice(self):
        from training.trainer import TrainerConfig

        source = Path(
            inspect.getfile(TrainerConfig)
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name != "TrainerConfig":
                continue
            names = [
                target.id
                for statement in node.body
                if isinstance(statement, ast.AnnAssign)
                for target in [statement.target]
                if isinstance(target, ast.Name)
            ]
            duplicates = {n for n in names if names.count(n) > 1}
            assert not duplicates, f"duplicate fields: {duplicates}"

    def test_the_effective_field_set_is_unique(self):
        from training.trainer import TrainerConfig

        names = [f.name for f in dataclasses.fields(TrainerConfig)]
        assert len(names) == len(set(names))

    def test_gradient_accumulation_is_a_real_field(self):
        from training.trainer import TrainerConfig

        names = {f.name for f in dataclasses.fields(TrainerConfig)}
        assert "gradient_accumulation_steps" in names
        assert "grad_clip_norm" in names


# ===========================================================================
# I2 / I3 / I4 - no duplicated blocks
# ===========================================================================
class TestNoDuplicatedBlocks:
    def test_the_metadata_join_imports_each_module_once(self):
        source = (ROOT / "data" / "metadata_join.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)

        modules = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        ]
        assert len(modules) == len(set(modules)), modules

    def test_the_missing_annotation_warning_is_emitted_once(self):
        source = (ROOT / "data" / "metadata_join.py").read_text(
            encoding="utf-8"
        )

        marker = "manifest row(s) have no "
        assert source.count(marker) == 1, source.count(marker)

    def test_the_split_frame_comment_is_not_duplicated(self):
        source = (ROOT / "data" / "pipeline.py").read_text(encoding="utf-8")

        marker = "# -- split frames"
        assert source.count(marker) == 1, source.count(marker)


# ===========================================================================
# I5 - segmentation_blend controls the behaviour
# ===========================================================================
class TestSegmentationBlendConfiguration:
    def _images_and_mask(self):
        images = torch.randn(2, 3, 16, 16)
        mask = torch.zeros(2, 1, 16, 16)
        mask[:, :, 4:12, 4:12] = 1.0
        return images, mask

    def test_the_lesion_focused_blend_replaces_the_background_with_the_mean(self, light_model):
        model = light_model(
            use_attention=False,
            use_metadata=False,
            metadata_dim=0,
            segmentation_blend="lesion_focused",
        )
        images, mask = self._images_and_mask()

        blended = model.apply_segmentation(images, mask)

        expected = images.mean(dim=(2, 3), keepdim=True)
        background = blended[:, :, 0:4, 0:4]
        assert torch.allclose(
            background, expected.expand_as(background), atol=1e-5
        )

    def test_the_lesion_region_is_preserved(self, light_model):
        model = light_model(
            use_attention=False,
            use_metadata=False,
            metadata_dim=0,
            segmentation_blend="lesion_focused",
        )
        images, mask = self._images_and_mask()

        blended = model.apply_segmentation(images, mask)

        assert torch.allclose(
            blended[:, :, 4:12, 4:12], images[:, :, 4:12, 4:12], atol=1e-6
        )

    def test_the_geometry_is_preserved(self, light_model):
        model = light_model(
            use_attention=False,
            use_metadata=False,
            metadata_dim=0,
        )
        images, mask = self._images_and_mask()

        blended = model.apply_segmentation(images, mask)

        assert blended.shape == images.shape

    def test_the_mask_blend_zeroes_the_background(self, light_model):
        model = light_model(
            use_attention=False,
            use_metadata=False,
            metadata_dim=0,
            segmentation_blend="mask",
        )
        images, mask = self._images_and_mask()

        blended = model.apply_segmentation(images, mask)

        assert torch.allclose(blended[:, :, 0, 0], torch.zeros(2, 3))

    def test_the_none_blend_leaves_the_image_untouched(self, light_model):
        model = light_model(
            use_attention=False,
            use_metadata=False,
            metadata_dim=0,
            segmentation_blend="none",
        )
        images, mask = self._images_and_mask()

        blended = model.apply_segmentation(images, mask)

        assert torch.allclose(blended, images, atol=1e-6)

    def test_an_unknown_blend_is_rejected_at_construction(self, light_model):
        with pytest.raises(ValueError, match="segmentation blend"):
            light_model(segmentation_blend="not_a_blend")


# ===========================================================================
# I6 - architecture_version is meaningful
# ===========================================================================
class TestArchitectureVersionIsMeaningful:
    def test_version_one_uses_the_legacy_pre_fusion_position(self, light_model):
        model = light_model(
            attention_type="cbam",
            attention_apply_on="fused_vector",
            architecture_version=1,
            use_metadata=False,
            metadata_dim=0,
        )

        assert model.attention_apply_on == "features"
        assert model.attention_after_fusion is False

    def test_version_two_uses_the_decision_a_position(self, light_model):
        model = light_model(architecture_version=2)

        assert model.attention_apply_on == "fused_vector"
        assert model.attention_after_fusion is True

    def test_an_unknown_version_is_rejected_at_construction(self, light_model):
        with pytest.raises(ValueError, match="architecture_version"):
            light_model(architecture_version=7)

    def test_version_one_still_loads_the_legacy_graph(self, light_model):
        """The legacy path must remain constructible and forwardable."""
        model = light_model(
            attention_type="cbam",
            attention_apply_on="features",
            architecture_version=1,
            use_metadata=False,
            metadata_dim=0,
        )
        model.eval()

        with torch.no_grad():
            logits = model(torch.randn(2, 3, 224, 224))

        assert logits.shape == (2, 7)


# ===========================================================================
# I7 - the special location states are not anatomical categories
# ===========================================================================
class TestSpecialLocationStates:
    def _encoder(self):
        encoder = MetadataEncoder(
            MetadataConfig(
                numerical=["age"], categorical=["location_normalized"]
            )
        )
        encoder.fit(
            [
                {"age": "40", "location_normalized": "head/neck"},
                {"age": "45", "location_normalized": "anterior torso"},
                {"age": "50", "location_normalized": UNMAPPED_TOKEN},
                {"age": "55", "location_normalized": UNKNOWN_TOKEN},
                {"age": "60", "location_normalized": MISSING_TOKEN},
            ]
        )
        return encoder

    def test_the_special_states_occupy_reserved_slots(self):
        vocabulary = self._encoder().categorical_vocabularies[
            "location_normalized"
        ]

        assert vocabulary[MISSING_TOKEN] == 0
        assert vocabulary[UNKNOWN_TOKEN] == 1
        assert vocabulary[UNMAPPED_TOKEN] == 2

    def test_the_anatomical_categories_are_present_as_well(self):
        vocabulary = self._encoder().categorical_vocabularies[
            "location_normalized"
        ]

        assert "head/neck" in vocabulary
        assert "anterior torso" in vocabulary

    def test_an_unseen_value_falls_back_to_the_unknown_state(self):
        encoder = self._encoder()
        vocabulary = encoder.categorical_vocabularies["location_normalized"]

        vector = encoder.transform(
            {"age": "40", "location_normalized": "left elbow"}
        )

        assert vector[2 + vocabulary[UNKNOWN_TOKEN]] == 1.0

    def test_the_special_states_do_not_consume_ordinary_slots(self):
        """The three states are states, not anatomical categories."""
        encoder = self._encoder()
        vocabulary = encoder.categorical_vocabularies["location_normalized"]

        ordinary = [
            key
            for key in vocabulary
            if key not in (MISSING_TOKEN, UNKNOWN_TOKEN, UNMAPPED_TOKEN)
        ]
        # Every ordinary category is indexed after the three reserved slots.
        assert all(
            vocabulary[key] >= 3 for key in ordinary
        ), vocabulary
        assert len(ordinary) == 2


# ===========================================================================
# B1 - the Grad-CAM script matches the real APIs
# ===========================================================================
class TestGradCamExampleScript:
    def test_the_script_imports(self):
        module = importlib.import_module("scripts.generate_gradcam_examples")

        assert module is not None

    def test_the_script_uses_the_real_model_loading_api(self):
        """``utils.checkpoints`` does not exist; the loader lives elsewhere."""
        assert not (ROOT / "utils" / "checkpoints.py").exists()

        from evaluation.evaluate import load_model

        parameters = list(inspect.signature(load_model).parameters)
        assert "checkpoint_path" in parameters
        assert "config" in parameters

    def test_the_script_uses_the_real_dataset_signature(self):
        from data.datasets import SkinCancerDataset

        parameters = list(
            inspect.signature(SkinCancerDataset.__init__).parameters
        )
        assert "preprocess_config" in parameters
        assert "pipeline" not in parameters

    def test_the_script_source_does_not_use_the_wrong_apis(self):
        source = (ROOT / "scripts" / "generate_gradcam_examples.py").read_text(
            encoding="utf-8"
        )

        assert "from utils.checkpoints import" not in source
        assert "pipeline=build_preprocessing_pipeline" not in source
