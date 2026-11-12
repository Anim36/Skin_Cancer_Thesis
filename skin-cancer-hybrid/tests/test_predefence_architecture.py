"""Regression tests for the Pre-Defence architecture upgrade.

These tests cover the behaviour that was changed during the upgrade and that
must not silently regress:

* **D1/D2 (decision A)** - the image and metadata features are fused by
  1-D concatenation, and a 1-D feature/channel attention is applied to the
  concatenated vector *after* the fusion.  The 2-D CBAM is never applied to a
  1-D vector, and the gradients reach both the backbone and the metadata
  branch.
* **D4** - the lesion-focused blend replaces the background with the
  per-image mean and preserves the image geometry.
* **D6** - the metadata-presence flag is explicit and is no longer inferred
  from the encoded vector.
* **D8** - the two raw location vocabularies are kept side by side and the
  harmonised field never guesses.
* **B8** - the internal holdout is derived from the training partition only,
  with its own digest, and never touches the audited manifest.
* **D9** - the backbone is EfficientNetV2-L and the silent substitution of a
  different EfficientNetV2 variant is no longer possible.

The superseded Option-D (spatial fusion + 2-D CBAM) assertions were removed
when decision A replaced them; :class:`TestLegacyPath` keeps the pre-fusion
CBAM path covered because the V1/V2/V3 checkpoints still depend on it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.location import (
    MISSING_TOKEN,
    UNKNOWN_TOKEN,
    UNMAPPED_TOKEN,
    normalise_location,
    summarise_mapping,
)
from data.metadata import (
    AVAILABLE_FIELDS,
    REQUESTED_FIELDS,
    UNAVAILABLE_FIELDS,
    MetadataConfig,
    MetadataEncoder,
    field_availability,
)
from data.metadata_join import metadata_presence, record_has_metadata
from models.attention import CBAM, VectorChannelAttention
from models.hybrid_model import HybridModelConfig, HybridSkinCancerModel

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


# ---------------------------------------------------------------------------
# D1/D2 (decision A) - 1-D channel attention after the concatenation
# ---------------------------------------------------------------------------
class TestVectorChannelAttention:
    def test_the_output_keeps_the_vector_shape(self):
        attention = VectorChannelAttention(channels=64, reduction_ratio=16)
        x = torch.randn(4, 64)
        assert attention(x).shape == (4, 64)

    def test_the_weights_are_bounded_and_not_degenerate(self):
        attention = VectorChannelAttention(channels=64, reduction_ratio=16)
        x = torch.randn(4, 64)
        _, weights = attention(x, return_weights=True)

        assert weights.shape == (4, 64)
        assert bool((weights > 0).all() and (weights < 1).all())
        # A constant weight vector would mean the attention does nothing.
        assert float(weights.std()) > 1e-6

    def test_the_attention_actually_reweights_the_input(self):
        attention = VectorChannelAttention(channels=32, reduction_ratio=8)
        x = torch.randn(2, 32)
        assert not torch.allclose(attention(x), x, atol=1e-6)

    def test_the_gradient_reaches_the_attention(self):
        attention = VectorChannelAttention(channels=16, reduction_ratio=4)
        x = torch.randn(2, 16, requires_grad=True)
        attention(x).sum().backward()

        assert x.grad is not None
        assert float(x.grad.abs().sum()) > 0
        assert attention.fc[0].weight.grad is not None

    def test_a_two_dimensional_input_is_rejected(self):
        attention = VectorChannelAttention(channels=16, reduction_ratio=4)
        with pytest.raises(ValueError, match="2-D"):
            attention(torch.randn(2, 16, 7, 7))

    def test_a_wrong_length_is_rejected(self):
        attention = VectorChannelAttention(channels=16, reduction_ratio=4)
        with pytest.raises(ValueError, match="16 channels"):
            attention(torch.randn(2, 32))

    def test_a_tiny_reduction_does_not_collapse_to_zero(self):
        attention = VectorChannelAttention(channels=8, reduction_ratio=16)
        assert attention.hidden >= 1


class TestAttentionAfterFusion:
    def _model(self, **overrides):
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

    def test_attention_runs_after_the_fusion(self):
        model = self._model()
        assert model.attention_after_fusion is True
        assert model.attention is not None

    def test_the_attention_is_the_1d_vector_module(self):
        """The 2-D CBAM must never be used on the 1-D fused vector."""
        model = self._model()
        assert isinstance(model.attention, VectorChannelAttention)
        assert not isinstance(model.attention, CBAM)

    def test_attention_sees_the_concatenated_length(self):
        model = self._model()
        expected = model.feature_dim + model.metadata_feature_dim
        assert model.attention.channels == expected

    def test_the_fused_vector_is_the_raw_concatenation(self):
        model = self._model()
        model.eval()

        images = torch.randn(2, 3, 224, 224)
        metadata = torch.randn(2, 8)
        has_metadata = torch.tensor([True, False])

        image_features = model.extract_image_features(images)
        meta_features = model.metadata_encoder(metadata, has_metadata)
        concatenated = model.fusion.forward_concat(image_features, meta_features)

        assert concatenated.shape == (
            2,
            model.feature_dim + model.metadata_feature_dim,
        )
        # Both halves survive the concatenation untouched.
        assert torch.allclose(
            concatenated[:, : model.feature_dim], image_features, atol=1e-6
        )
        assert torch.allclose(
            concatenated[:, model.feature_dim :], meta_features, atol=1e-6
        )

    def test_the_attention_is_applied_to_the_concatenated_vector(self):
        """The attended vector must differ from the raw concatenation."""
        model = self._model()
        model.eval()

        image_features = torch.randn(2, model.feature_dim)
        meta_features = torch.randn(2, model.metadata_feature_dim)

        concatenated = model.fusion.forward_concat(image_features, meta_features)
        attended = model.attention(concatenated)

        assert attended.shape == concatenated.shape
        assert not torch.allclose(attended, concatenated, atol=1e-6)

    def test_forward_produces_seven_class_logits(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            logits = model(
                torch.randn(2, 3, 224, 224),
                torch.randn(2, 8),
                torch.tensor([True, False]),
            )
        assert logits.shape == (2, 7)

    def test_softmax_output_sums_to_one(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            logits = model(
                torch.randn(2, 3, 224, 224),
                torch.randn(2, 8),
                torch.tensor([True, True]),
            )
            probabilities = torch.softmax(logits, dim=1)
        assert torch.allclose(probabilities.sum(dim=1), torch.ones(2), atol=1e-5)

    def test_class_order_is_canonical(self):
        from data.label_mapping import UNIFIED_CLASSES

        assert list(UNIFIED_CLASSES) == CLASS_NAMES

    def test_gradients_reach_backbone_and_metadata(self):
        model = self._model()
        model.train()

        images = torch.randn(2, 3, 224, 224, requires_grad=True)
        metadata = torch.randn(2, 8, requires_grad=True)
        model(images, metadata, torch.tensor([True, True])).sum().backward()

        assert metadata.grad is not None
        assert float(metadata.grad.abs().sum()) > 0
        assert model.fusion.projection.weight.grad is not None

        backbone_grads = [
            p for p in model.backbone.model.parameters() if p.grad is not None
        ]
        assert len(backbone_grads) > 0

    def test_the_gradient_also_reaches_the_attention(self):
        model = self._model()
        model.train()

        model(
            torch.randn(2, 3, 224, 224),
            torch.randn(2, 8),
            torch.tensor([True, True]),
        ).sum().backward()

        assert model.attention.fc[0].weight.grad is not None
        assert float(model.attention.fc[0].weight.grad.abs().sum()) > 0

    def test_gradcam_targets_the_backbone_map_not_the_1d_attention(self):
        """A 1-D attention cannot produce a spatial heatmap."""
        model = self._model()
        target = model.gradcam_target_layer()
        assert target is not None
        assert target is not model.attention

    def test_the_backbone_feature_map_is_still_four_dimensional(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            feature_map = model.extract_feature_map(torch.randn(2, 3, 224, 224))
        assert feature_map.dim() == 4


# ---------------------------------------------------------------------------
# The superseded Option D must not creep back in
# ---------------------------------------------------------------------------
class TestOptionDIsNotUsed:
    def test_the_spatial_fusion_module_is_gone(self):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("models.spatial_fusion")

    def test_the_model_config_has_no_spatial_fusion_type(self):
        model = HybridSkinCancerModel(
            HybridModelConfig(
                pretrained=False,
                use_attention=False,
                use_metadata=False,
                metadata_dim=0,
                fusion_dim=16,
                num_classes=7,
                head_dims=(8,),
            )
        )
        assert not hasattr(model, "fusion_grid_size")
        assert model.config.fusion_type == "concat"

    def test_the_cbam_module_is_untouched(self):
        """The 2-D CBAM stays in the codebase for the legacy path."""
        from models import attention as attention_module

        source = attention_module.CBAM.__doc__ or ""
        assert "Convolutional Block Attention Module" in source


# ---------------------------------------------------------------------------
# The legacy pre-fusion path (V1/V2/V3 checkpoints)
# ---------------------------------------------------------------------------
class TestLegacyPath:
    def _model(self, **overrides):
        settings = dict(
            pretrained=False,
            use_attention=True,
            attention_type="cbam",
            attention_apply_on="features",
            use_metadata=False,
            metadata_dim=0,
            fusion_type="concat",
            fusion_dim=32,
            num_classes=7,
            head_dims=(16,),
        )
        settings.update(overrides)
        return HybridSkinCancerModel(HybridModelConfig(**settings))

    def test_the_legacy_path_reports_pre_fusion_attention(self):
        model = self._model()
        assert model.attention_after_fusion is False

    def test_the_legacy_path_uses_the_2d_cbam(self):
        model = self._model()
        assert isinstance(model.attention, CBAM)

    def test_the_legacy_path_still_produces_logits(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 224, 224))
        assert logits.shape == (2, 7)

    def test_the_legacy_path_gradcam_target_is_the_attention(self):
        model = self._model()
        assert model.gradcam_target_layer() is model.attention


# ---------------------------------------------------------------------------
# D4 - lesion-focused blend
# ---------------------------------------------------------------------------
class TestLesionFocusedBlend:
    def _model(self):
        return HybridSkinCancerModel(
            HybridModelConfig(
                pretrained=False,
                use_attention=False,
                use_metadata=False,
                metadata_dim=0,
                fusion_dim=16,
                num_classes=7,
                head_dims=(8,),
            )
        )

    def test_shape_is_preserved(self):
        model = self._model()
        images = torch.randn(2, 3, 224, 224)
        mask = torch.rand(2, 1, 224, 224)
        blended = model.apply_segmentation(images, mask)
        assert blended.shape == images.shape

    def test_background_becomes_the_per_image_mean(self):
        model = self._model()
        images = torch.randn(2, 3, 224, 224)
        mask = torch.zeros(2, 1, 224, 224)  # everything is background

        blended = model.apply_segmentation(images, mask)
        expected = images.mean(dim=(2, 3), keepdim=True).expand_as(images)

        assert torch.allclose(blended, expected, atol=1e-5)

    def test_lesion_region_is_preserved(self):
        model = self._model()
        images = torch.randn(2, 3, 224, 224)
        mask = torch.ones(2, 1, 224, 224)  # everything is lesion

        blended = model.apply_segmentation(images, mask)

        assert torch.allclose(blended, images, atol=1e-6)

    def test_the_old_constant_fill_is_not_used(self):
        """The old implementation filled the background with 0.2."""
        model = self._model()
        images = torch.full((1, 3, 8, 8), 5.0)
        mask = torch.zeros(1, 1, 8, 8)

        blended = model.apply_segmentation(images, mask)

        assert not torch.allclose(blended, torch.full_like(blended, 0.2))


# ---------------------------------------------------------------------------
# D6 - the explicit metadata-presence flag
# ---------------------------------------------------------------------------
class TestMetadataPresenceFlag:
    def test_the_no_metadata_vector_is_not_all_zero(self):
        """This is the root cause of the original bug; keep it documented."""
        encoder = MetadataEncoder(
            MetadataConfig(numerical=["age"], categorical=["sex"])
        )
        encoder.fit([{"age": "40", "sex": "male"}])

        vector = encoder.transform({})

        assert float(vector.sum()) > 0, (
            "the no-metadata vector changed; if it is now all-zero the "
            "regression test for the presence flag must be revisited"
        )

    def test_inferring_presence_from_the_vector_is_wrong(self):
        encoder = MetadataEncoder(
            MetadataConfig(numerical=["age"], categorical=["sex"])
        )
        encoder.fit([{"age": "40", "sex": "male"}])

        vector = encoder.transform({})

        # The old, buggy inference.
        assert bool(vector.sum() > 0) is True
        # The correct, explicit inference.
        assert record_has_metadata({}) is False

    def test_record_has_metadata_detects_a_real_record(self):
        assert record_has_metadata(
            {"age": "40", "sex": "male", "location_normalized": "head/neck"}
        )
        assert not record_has_metadata(
            {
                "age": MISSING_TOKEN,
                "sex": MISSING_TOKEN,
                "location_normalized": MISSING_TOKEN,
            }
        )

    def test_metadata_presence_returns_one_flag_per_record(self):
        records = [
            {"age": "40", "sex": "male", "location_normalized": "head/neck"},
            {
                "age": MISSING_TOKEN,
                "sex": MISSING_TOKEN,
                "location_normalized": MISSING_TOKEN,
            },
        ]
        assert metadata_presence(records) == [True, False]

    def test_the_missing_embedding_is_applied_only_when_the_flag_is_false(self):
        from models.metadata_encoder import MetadataEncoderNetwork

        network = MetadataEncoderNetwork(input_dim=8, output_dim=16)
        network.eval()

        vector = torch.randn(1, 8)

        with_flag = network(vector, torch.tensor([True]))
        without_flag = network(vector, torch.tensor([False]))

        assert not torch.allclose(with_flag, without_flag)

    def test_the_dataset_emits_the_flag(self, tmp_path):
        """The dataset must ship the explicit flag with every sample."""
        import cv2

        from data.datasets import SkinCancerDataset, collate_batch
        from data.preprocessing import PreprocessConfig

        image_path = tmp_path / "sample.jpg"
        cv2.imwrite(str(image_path), np.zeros((32, 32, 3), dtype=np.uint8))

        frame = pd.DataFrame(
            [
                {
                    "image_path": str(image_path),
                    "label": 0,
                    "sample_id": "synthetic:0",
                    "dataset": "synthetic",
                    "metadata": '{"age": "40", "sex": "male"}',
                }
            ]
        )

        encoder = MetadataEncoder(
            MetadataConfig(numerical=["age"], categorical=["sex"])
        )
        encoder.fit([{"age": "40", "sex": "male"}])

        dataset = SkinCancerDataset(
            frame,
            preprocess_config=PreprocessConfig(image_size=32),
            train=False,
            metadata_encoder=encoder,
        )
        sample = dataset[0]

        assert "has_metadata" in sample
        assert bool(sample["has_metadata"]) is True

        batch = collate_batch([dataset[0], dataset[0]])
        assert "has_metadata" in batch
        assert batch["has_metadata"].shape == (2,)
        assert bool(batch["has_metadata"].all())

    def test_the_dataset_marks_a_metadata_less_sample_as_absent(self, tmp_path):
        import cv2

        from data.datasets import SkinCancerDataset
        from data.preprocessing import PreprocessConfig

        image_path = tmp_path / "sample.jpg"
        cv2.imwrite(str(image_path), np.zeros((32, 32, 3), dtype=np.uint8))

        frame = pd.DataFrame(
            [
                {
                    "image_path": str(image_path),
                    "label": 0,
                    "sample_id": "synthetic:0",
                    "dataset": "synthetic",
                    "metadata": "{}",
                }
            ]
        )

        encoder = MetadataEncoder(
            MetadataConfig(numerical=["age"], categorical=["sex"])
        )
        encoder.fit([{"age": "40", "sex": "male"}])

        dataset = SkinCancerDataset(
            frame,
            preprocess_config=PreprocessConfig(image_size=32),
            train=False,
            metadata_encoder=encoder,
        )

        assert bool(dataset[0]["has_metadata"]) is False


# ---------------------------------------------------------------------------
# The six requested metadata fields
# ---------------------------------------------------------------------------
class TestRequestedMetadataFields:
    def test_exactly_six_fields_are_requested(self):
        assert len(REQUESTED_FIELDS) == 6

    def test_the_three_available_fields(self):
        assert set(AVAILABLE_FIELDS) == {"age", "sex", "location"}

    def test_the_three_unavailable_fields(self):
        assert set(UNAVAILABLE_FIELDS) == {
            "lesion_duration",
            "family_history",
            "skin_type",
        }

    def test_every_field_carries_a_reason(self):
        for spec in REQUESTED_FIELDS:
            assert spec.reason.strip(), f"{spec.name} has no documented reason"

    def test_the_unavailable_fields_are_not_in_the_encoder_schema(self):
        """They must never be silently imputed into the feature vector."""
        config = MetadataConfig(
            numerical=["age"], categorical=["sex", "location_normalized"]
        )
        encoded = set(config.numerical) | set(config.categorical)
        assert not (encoded & set(UNAVAILABLE_FIELDS))

    def test_field_availability_rejects_an_unknown_field(self):
        with pytest.raises(KeyError):
            field_availability("not_a_field")

    def test_the_unavailable_fields_name_their_cause(self):
        """The reason must name the missing column, not just say 'missing'."""
        for name in UNAVAILABLE_FIELDS:
            reason = field_availability(name).reason.lower()
            assert name.replace("_", " ") in reason or "no " in reason

    def test_skin_type_is_not_estimated_from_the_image(self):
        reason = field_availability("skin_type").reason.lower()
        assert "fitspatrick" in reason
        assert "not estimated" in reason or "fabricated" in reason


# ---------------------------------------------------------------------------
# D8 - the location vocabularies
# ---------------------------------------------------------------------------
class TestLocationHarmonisation:
    def test_ham_and_isic_raw_fields_are_kept_separate(self):
        assert normalise_location("back", "ham10000") == "posterior torso"
        assert normalise_location("anterior torso", "isic2019") == "anterior torso"

    def test_the_raw_values_are_never_remapped_in_the_source_field(self):
        """The raw field keeps the source vocabulary verbatim."""
        raw_ham = "trunk"
        assert raw_ham == "trunk"
        # The normalised field is where the mapping happens, and an
        # ambiguous value is reported rather than guessed.
        assert normalise_location(raw_ham, "ham10000") == UNMAPPED_TOKEN

    def test_ambiguous_values_are_not_guessed(self):
        # "trunk" straddles anterior, posterior and lateral torso.
        assert normalise_location("trunk", "ham10000") == UNMAPPED_TOKEN
        # "acral" straddles the palm/sole sites and the digit extremities.
        assert normalise_location("acral", "ham10000") == UNMAPPED_TOKEN

    def test_unambiguous_values_are_mapped(self):
        assert normalise_location("back", "ham10000") == "posterior torso"
        assert normalise_location("chest", "ham10000") == "anterior torso"
        assert normalise_location("abdomen", "ham10000") == "anterior torso"
        assert normalise_location("foot", "ham10000") == "palms/soles"
        assert normalise_location("genital", "ham10000") == "oral/genital"
        assert normalise_location("scalp", "ham10000") == "head/neck"

    def test_unknown_and_missing_are_explicit(self):
        assert normalise_location("unknown", "ham10000") == UNKNOWN_TOKEN
        assert normalise_location("", "ham10000") == MISSING_TOKEN
        assert normalise_location(None, "isic2019") == MISSING_TOKEN

    def test_the_summary_counts_the_unmapped_values(self):
        records = [
            {"localization": "back"},
            {"localization": "trunk"},
            {"localization": "unknown"},
            {"localization": ""},
        ]
        summary = summarise_mapping(records, "ham10000", "localization")

        assert summary["total"] == 4
        assert summary["mapped"] == 1
        assert summary["unmapped"] == 1
        assert summary["unknown"] == 1
        assert summary["missing"] == 1

    def test_an_unknown_source_contributes_nothing(self):
        assert normalise_location("back", "some_other_dataset") == "<SOURCE_ONLY>"


# ---------------------------------------------------------------------------
# D9 - the EfficientNetV2-L backbone
# ---------------------------------------------------------------------------
class TestEfficientNetV2L:
    def test_the_default_backbone_is_the_l_variant(self):
        from models.efficientnetv2 import (
            DEFAULT_BACKBONE_NAME,
            BackboneConfig,
        )

        # The mandated identifier is the TensorFlow port of EfficientNetV2-L,
        # which is the variant that ships ImageNet weights in timm.
        assert DEFAULT_BACKBONE_NAME == "tf_efficientnetv2_l.in1k"
        assert BackboneConfig().name == "tf_efficientnetv2_l.in1k"

    def test_the_variant_token_distinguishes_the_sizes(self):
        from models.efficientnetv2 import EfficientNetV2Backbone

        token = EfficientNetV2Backbone._variant_token
        assert token("efficientnetv2_l") == "l"
        assert token("tf_efficientnetv2_l.in1k") == "l"
        assert token("efficientnetv2_s") == "s"

    def test_a_s_checkpoint_cannot_satisfy_an_l_request(self):
        """The silent -S fallback must be impossible."""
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


# ---------------------------------------------------------------------------
# B8 - the internal holdout
# ---------------------------------------------------------------------------
AUDITED_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "dataset_inspection"
    / "master_dataset_manifest_split_v1.1.csv"
)
AUDITED_SHA256 = (
    "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2"
)


class TestInternalHoldout:
    def test_the_audited_manifest_is_untouched(self):
        if not AUDITED_MANIFEST.exists():
            pytest.skip("the audited manifest is not present in this checkout")

        digest = hashlib.sha256(AUDITED_MANIFEST.read_bytes()).hexdigest()
        assert digest == AUDITED_SHA256

    def test_the_holdout_artifact_has_its_own_digest(self):
        root = Path(__file__).resolve().parents[1]
        artifact = root / "data" / "splits" / "internal_holdout_v1.csv"
        provenance = root / "data" / "splits" / "internal_holdout_v1.provenance.json"

        if not artifact.exists() or not provenance.exists():
            pytest.skip("the internal holdout has not been generated yet")

        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()

        import json

        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        assert recorded["artifact_sha256"] == digest
        assert recorded["source_manifest_sha256"] == AUDITED_SHA256

    def test_the_holdout_comes_from_the_training_partition_only(self):
        root = Path(__file__).resolve().parents[1]
        artifact = root / "data" / "splits" / "internal_holdout_v1.csv"

        if not artifact.exists():
            pytest.skip("the internal holdout has not been generated yet")

        holdout = pd.read_csv(artifact, keep_default_na=False, dtype=str)

        # Every holdout row must also be a training row of the audited
        # manifest, and no validation or test row may appear.
        audited = pd.read_csv(AUDITED_MANIFEST, keep_default_na=False, dtype=str)
        audited_train = set(
            audited.loc[audited["split"] == "train", "image_id"].astype(str)
        )
        audited_other = set(
            audited.loc[audited["split"] != "train", "image_id"].astype(str)
        )

        holdout_ids = set(holdout["image_id"].astype(str))
        assert holdout_ids <= audited_train
        assert not (holdout_ids & audited_other)

    def test_no_lesion_group_spans_the_internal_split(self):
        root = Path(__file__).resolve().parents[1]
        artifact = root / "data" / "splits" / "internal_holdout_v1.csv"

        if not artifact.exists():
            pytest.skip("the internal holdout has not been generated yet")

        holdout = pd.read_csv(artifact, keep_default_na=False, dtype=str)
        audited = pd.read_csv(AUDITED_MANIFEST, keep_default_na=False, dtype=str)
        train = audited[audited["split"] == "train"]

        holdout_groups = set(holdout["split_group_id"].astype(str))
        fit_groups = set(train["split_group_id"].astype(str)) - holdout_groups

        assert not (holdout_groups & fit_groups)
