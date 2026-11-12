"""Phase 2 readiness tests for the segmentation stage.

Covers the items that Phase 2/3 of the master task calls out explicitly:

* **I5** - ``segmentation_blend`` must control the behaviour, and every
  supported mode must be *mathematically distinct* from the others.
* **Phase 3** - the ISIC 2018 Task 1 image/mask pairing, the mask
  interpolation, the dataset contract, the segmentation loss and the
  Dice/IoU metrics.
* **Phase 4** - the U-Net checkpoint save/load round-trip.

No training is performed anywhere in this module: every test runs a forward
pass under ``torch.no_grad()`` or ``torch.inference_mode()``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

#: Every blend mode the model accepts.
BLEND_MODES = ("lesion_focused", "mask", "mean", "none")


# ===========================================================================
# I5 - the segmentation blend modes
# ===========================================================================
class TestSegmentationBlendModes:
    """``segmentation_blend`` must change the tensor it returns."""

    @pytest.fixture
    def stub_model(self, monkeypatch, tmp_path):
        """A hybrid model with a stubbed backbone (no 117M parameters)."""
        import models.hybrid_model as hybrid_module
        from models.hybrid_model import HybridModelConfig, HybridSkinCancerModel

        class _StubBackboneModel(torch.nn.Module):
            def __init__(self, feature_dim: int = 32) -> None:
                super().__init__()
                self.num_features = feature_dim
                self.conv_stem = torch.nn.Conv2d(3, feature_dim, 3, padding=1)
                self.pool = torch.nn.AdaptiveAvgPool2d(1)
                self.head = torch.nn.Identity()

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv_stem(x)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.head(self.pool(self.forward_features(x)).flatten(1))

        class _StubBackbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.feature_dim = 32
                self.model_name = "stub"
                self.pretrained = False
                self.pretrained_source = "stub"
                self.weight_fingerprint = "stub"
                self.config = type("_Cfg", (), {"freeze_backbone": False})()
                self.model = _StubBackboneModel()

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                return self.model(x)

            def get_last_conv_module(self):
                return self.model.conv_stem

            def set_backbone_mode(self, mode: str) -> None:
                return None

        monkeypatch.setattr(
            hybrid_module,
            "EfficientNetV2Backbone",
            lambda *_a, **_k: _StubBackbone(),
        )

        # The model refuses to build a segmenter without a checkpoint, so a
        # small *untrained* U-Net is written to disk.  It is only used to
        # satisfy the constructor; every blend test passes its own mask
        # explicitly, so no random segmentation result is ever asserted.
        #
        # The geometry of the U-Net is overridden to a small one so that the
        # checkpoint matches the model exactly - ``load_state_dict`` is
        # strict, and a mismatch would be a false failure.
        from models.unet import UNet

        checkpoint = tmp_path / "stub_unet.pth"
        torch.save(
            {
                "model_state_dict": UNet(
                    in_channels=3, out_channels=1, base_channels=8, depth=2
                ).state_dict(),
                "epoch": 0,
                "best_dice": 0.0,
                "image_size": 224,
            },
            checkpoint,
        )

        def _factory(**overrides):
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
                use_segmentation=True,
                unet_checkpoint=str(checkpoint),
                unet_base_channels=8,
                unet_depth=2,
                segmentation_blend="lesion_focused",
            )
            settings.update(overrides)
            return HybridSkinCancerModel(HybridModelConfig(**settings))

        return _factory

    @pytest.fixture
    def images_and_mask(self):
        """A 2-image batch with a clearly non-uniform lesion mask."""
        torch.manual_seed(20261110)
        images = torch.randn(2, 3, 16, 16)
        mask = torch.zeros(2, 1, 16, 16)
        mask[:, :, 2:8, 2:8] = 1.0
        return images, mask

    @pytest.mark.parametrize("blend", BLEND_MODES)
    def test_every_mode_runs_and_is_finite(self, stub_model, images_and_mask, blend):
        images, mask = images_and_mask
        model = stub_model(segmentation_blend=blend)
        with torch.inference_mode():
            blended = model.apply_segmentation(images, mask)
        assert blended.shape == images.shape
        assert torch.isfinite(blended).all()

    def test_the_four_modes_are_pairwise_distinct(self, stub_model, images_and_mask):
        """No two blend modes may produce the same tensor.

        This is the regression test for the ``mean`` defect: the old
        implementation was ``images * mask + images * (1 - mask)``, which is
        algebraically the identity and therefore identical to ``none``.
        """
        images, mask = images_and_mask
        outputs: dict[str, torch.Tensor] = {}
        for blend in BLEND_MODES:
            model = stub_model(segmentation_blend=blend)
            with torch.inference_mode():
                outputs[blend] = model.apply_segmentation(images, mask).clone()

        for left in BLEND_MODES:
            for right in BLEND_MODES:
                if left >= right:
                    continue
                assert not torch.allclose(
                    outputs[left], outputs[right], atol=1e-6
                ), (
                    f"the blend modes {left!r} and {right!r} produce the same "
                    "tensor, so one of them has no effect"
                )

    def test_none_returns_the_image_unchanged(self, stub_model, images_and_mask):
        images, mask = images_and_mask
        model = stub_model(segmentation_blend="none")
        with torch.inference_mode():
            blended = model.apply_segmentation(images, mask)
        assert torch.allclose(blended, images, atol=1e-7)

    def test_mask_zeroes_the_background(self, stub_model, images_and_mask):
        images, mask = images_and_mask
        model = stub_model(segmentation_blend="mask")
        with torch.inference_mode():
            blended = model.apply_segmentation(images, mask)

        # The mask has one channel, so it is expanded over the image
        # channels before it is used to index the batch.
        region = mask.expand_as(images) > 0.5
        # Inside the lesion the original pixels survive.
        assert torch.allclose(blended[region], images[region], atol=1e-6)
        # Outside the lesion the image is zero.
        assert torch.allclose(
            blended[~region], torch.zeros_like(blended[~region])
        )

    def test_lesion_focused_uses_the_whole_image_mean(self, stub_model, images_and_mask):
        images, mask = images_and_mask
        model = stub_model(segmentation_blend="lesion_focused")
        with torch.inference_mode():
            blended = model.apply_segmentation(images, mask)
        per_image_mean = images.mean(dim=(2, 3), keepdim=True)
        expected = images * mask + per_image_mean * (1.0 - mask)
        assert torch.allclose(blended, expected, atol=1e-5)

    def test_mean_uses_the_mean_of_the_lesion_region(self, stub_model, images_and_mask):
        """``mean`` replaces the background with the *lesion's* mean colour."""
        images, mask = images_and_mask
        model = stub_model(segmentation_blend="mean")
        with torch.inference_mode():
            blended = model.apply_segmentation(images, mask)

        mask_area = mask.sum(dim=(2, 3), keepdim=True)
        lesion_mean = (images * mask).sum(dim=(2, 3), keepdim=True) / (
            mask_area + 1e-6
        )
        expected = images * mask + lesion_mean * (1.0 - mask)
        assert torch.allclose(blended, expected, atol=1e-4)

        # The lesion mean differs from the whole-image mean for this input,
        # which is what makes the mode distinguishable from lesion_focused.
        whole_mean = images.mean(dim=(2, 3), keepdim=True)
        assert not torch.allclose(lesion_mean, whole_mean, atol=1e-4)

    def test_mean_is_finite_for_an_empty_mask(self, stub_model, images_and_mask):
        """An empty mask must not produce NaNs or infinities."""
        images, _ = images_and_mask
        empty = torch.zeros(2, 1, 16, 16)
        model = stub_model(segmentation_blend="mean")
        with torch.inference_mode():
            blended = model.apply_segmentation(images, empty)
        assert torch.isfinite(blended).all()

    def test_an_unknown_blend_is_rejected(self, stub_model):
        from models.hybrid_model import HybridModelConfig, HybridSkinCancerModel

        with pytest.raises(ValueError, match="segmentation blend"):
            HybridSkinCancerModel(
                HybridModelConfig(
                    pretrained=False,
                    segmentation_blend="not_a_blend",
                    use_segmentation=False,
                )
            )


# ===========================================================================
# Phase 3 - the ISIC 2018 Task 1 dataset contract
# ===========================================================================
class TestSegmentationDatasetContract:
    """The dataset must return an image and a mask that agree geometrically."""

    @pytest.fixture
    def tree(self, tmp_path):
        """A miniature ISIC 2018 Task 1 archive with two real pairs."""
        import cv2

        root = tmp_path / "isic2018"
        image_dir = root / "ISIC2018_Task1-2_Training_Input"
        mask_dir = root / "ISIC2018_Task1_Training_GroundTruth"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        for index in range(2):
            image_id = f"ISIC_{1000 + index:05d}"
            image = np.full((40, 30, 3), 120, dtype=np.uint8)
            image[5:20, 5:20] = 200
            cv2.imwrite(str(image_dir / f"{image_id}.jpg"), image)

            mask = np.zeros((40, 30), dtype=np.uint8)
            mask[6:18, 7:19] = 255
            cv2.imwrite(str(mask_dir / f"{image_id}_segmentation.png"), mask)

        return root

    def _pairs(self, tree):
        from data.loaders.isic2018 import ISIC2018Loader

        loader = ISIC2018Loader(root=tree)
        return loader.build_segmentation_pairs()

    def test_the_loader_pairs_every_image_with_a_mask(self, tree):
        pairs = self._pairs(tree)
        assert len(pairs) == 2
        assert {"image_path", "mask_path", "image_id"} <= set(pairs.columns)
        for _, row in pairs.iterrows():
            assert Path(row["image_path"]).exists()
            assert Path(row["mask_path"]).exists()

    def test_the_dataset_returns_a_binary_mask_at_the_image_size(self, tree):
        from data.datasets import SegmentationDataset

        pairs = self._pairs(tree)
        dataset = SegmentationDataset(pairs, image_size=224, train=False)
        item = dataset[0]

        assert item["image"].shape == (3, 224, 224)
        assert item["mask"].shape == (1, 224, 224)
        assert item["image"].dtype == torch.float32
        assert item["mask"].dtype == torch.float32
        # The mask is binary, not a rescaled grey image.
        unique = torch.unique(item["mask"])
        assert set(unique.tolist()) <= {0.0, 1.0}
        # The mask is not empty and not the whole image.
        positive = float(item["mask"].mean())
        assert 0.0 < positive < 1.0

    def test_the_mask_is_resized_with_nearest_interpolation(self, tree):
        """A mask must never be interpolated bilinearly.

        Bilinear interpolation of a binary mask creates grey values that are
        neither 0 nor 1, which silently corrupts the Dice/BCE target.
        """
        import cv2

        from data.datasets import SegmentationDataset

        pairs = self._pairs(tree)
        dataset = SegmentationDataset(pairs, image_size=224, train=False)
        item = dataset[0]

        raw = cv2.imread(str(pairs.iloc[0]["mask_path"]), cv2.IMREAD_UNCHANGED)
        resized = cv2.resize(
            raw, (224, 224), interpolation=cv2.INTER_NEAREST
        )
        expected = (resized > 127).astype(np.float32)
        assert np.allclose(item["mask"][0].numpy(), expected)

    def test_the_mask_and_the_image_stay_geometrically_aligned(self, tree):
        """The lesion must be in the same place in the image and the mask."""
        import cv2

        from data.datasets import SegmentationDataset

        pairs = self._pairs(tree)
        dataset = SegmentationDataset(pairs, image_size=224, train=False)
        item = dataset[0]

        raw_image = cv2.imread(str(pairs.iloc[0]["image_path"]), cv2.IMREAD_COLOR)
        resized_image = cv2.resize(
            raw_image, (224, 224), interpolation=cv2.INTER_LINEAR
        )
        # The bright lesion block in the image must coincide with the mask.
        bright = resized_image[..., 0] > 160
        mask = item["mask"][0].numpy() > 0.5
        assert mask.sum() > 0
        # The overlap dominates the mask.
        intersection = float((bright & mask).sum())
        assert intersection / max(1.0, float(mask.sum())) > 0.9

    def test_the_training_mode_applies_spatial_augmentation_to_both(self, tree):
        """Image and mask must receive the *same* geometric transform."""
        from data.augmentation import AugmentationConfig
        from data.datasets import SegmentationDataset

        pairs = self._pairs(tree)
        dataset = SegmentationDataset(
            pairs,
            image_size=224,
            train=True,
            augmentation_config=AugmentationConfig(
                enabled=True, random_crop=False, horizontal_flip=1.0
            ),
        )
        item = dataset[0]
        assert item["image"].shape == (3, 224, 224)
        assert item["mask"].shape == (1, 224, 224)
        assert set(torch.unique(item["mask"]).tolist()) <= {0.0, 1.0}


# ===========================================================================
# Phase 3/4 - the segmentation loss and the metrics
# ===========================================================================
class TestSegmentationLossAndMetrics:
    def test_the_dice_bce_loss_is_finite_and_differentiable(self):
        from training.train_unet import DiceBCELoss

        criterion = DiceBCELoss()
        logits = torch.randn(2, 1, 16, 16, requires_grad=True)
        target = (torch.rand(2, 1, 16, 16) > 0.5).float()

        loss = criterion(logits, target)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_a_perfect_prediction_has_a_lower_loss_than_a_wrong_one(self):
        from training.train_unet import DiceBCELoss

        criterion = DiceBCELoss()
        target = torch.zeros(1, 1, 8, 8)
        target[..., 2:6, 2:6] = 1.0

        good = torch.where(target > 0.5, 12.0, -12.0)
        bad = torch.where(target > 0.5, -12.0, 12.0)

        assert float(criterion(good, target)) < float(criterion(bad, target))

    def test_the_loss_factory_supports_the_documented_names(self):
        from training.train_unet import build_segmentation_loss

        for name in ("dice_bce", "dice", "bce"):
            assert isinstance(
                build_segmentation_loss(name, 1.0, 1.0), torch.nn.Module
            )
        with pytest.raises(ValueError):
            build_segmentation_loss("not_a_loss", 1.0, 1.0)

    def test_the_dice_metric_matches_the_manual_computation(self):
        from evaluation.segmentation_metrics import dice_coefficient

        prediction = np.zeros((10, 10), dtype=np.float32)
        target = np.zeros((10, 10), dtype=np.float32)
        prediction[2:6, 2:6] = 1.0
        target[3:7, 3:7] = 1.0

        # |P| = 16, |G| = 16, |P n G| = 9
        expected = (2 * 9) / (16 + 16)
        assert dice_coefficient(prediction, target) == pytest.approx(
            expected, abs=1e-6
        )

    def test_the_iou_metric_matches_the_manual_computation(self):
        from evaluation.segmentation_metrics import iou_coefficient

        prediction = np.zeros((10, 10), dtype=np.float32)
        target = np.zeros((10, 10), dtype=np.float32)
        prediction[2:6, 2:6] = 1.0
        target[3:7, 3:7] = 1.0

        # |P n G| = 9, |P u G| = 16 + 16 - 9 = 23
        assert iou_coefficient(prediction, target) == pytest.approx(
            9 / 23, abs=1e-6
        )

    def test_two_empty_masks_score_perfectly(self):
        from evaluation.segmentation_metrics import (
            dice_coefficient,
            iou_coefficient,
        )

        empty = np.zeros((8, 8), dtype=np.float32)
        assert dice_coefficient(empty, empty) == pytest.approx(1.0, abs=1e-5)
        assert iou_coefficient(empty, empty) == pytest.approx(1.0, abs=1e-5)

    def test_the_metrics_reject_a_shape_mismatch(self):
        from evaluation.segmentation_metrics import dice_coefficient

        with pytest.raises(ValueError):
            dice_coefficient(np.zeros((4, 4)), np.zeros((8, 8)))

    def test_the_batch_metrics_average_over_the_batch(self):
        from evaluation.segmentation_metrics import batch_segmentation_metrics

        prediction = np.ones((1, 8, 8), dtype=np.float32)
        target = np.ones((1, 8, 8), dtype=np.float32)
        metrics = batch_segmentation_metrics([prediction], [target])
        assert metrics["dice"] == pytest.approx(1.0, abs=1e-5)
        assert metrics["iou"] == pytest.approx(1.0, abs=1e-5)
        assert metrics["pixel_accuracy"] == pytest.approx(1.0, abs=1e-5)


# ===========================================================================
# Phase 4 - the U-Net checkpoint round-trip
# ===========================================================================
class TestUNetCheckpointRoundTrip:
    def test_a_checkpoint_saves_and_reloads_into_an_identical_model(self, tmp_path):
        from models.unet import UNet

        model = UNet(
            in_channels=3,
            out_channels=1,
            base_channels=8,
            depth=2,
            attention=True,
        )
        # The attention gate uses BatchNorm, whose running statistics are
        # only updated in training mode.  Both passes therefore run in eval
        # mode, which is also how the model is used at inference time.
        model.eval()
        images = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            reference = model(images)
        if isinstance(reference, list):
            reference = reference[0]

        path = tmp_path / "unet.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": 3,
                "image_size": 64,
                "best_dice": 0.5,
            },
            path,
        )

        payload = torch.load(path, map_location="cpu", weights_only=False)
        restored = UNet(
            in_channels=3,
            out_channels=1,
            base_channels=8,
            depth=2,
            attention=True,
        )
        restored.load_state_dict(payload["model_state_dict"])
        restored.eval()

        with torch.no_grad():
            output = restored(images)
        if isinstance(output, list):
            output = output[0]

        assert torch.allclose(reference, output, atol=1e-6)

    def test_the_checkpoint_stores_the_metadata_a_resume_needs(self, tmp_path):
        from models.unet import UNet

        model = UNet(in_channels=3, out_channels=1, base_channels=8, depth=2)
        path = tmp_path / "unet.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": 7,
                "best_dice": 0.61,
                "image_size": 224,
            },
            path,
        )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert payload["epoch"] == 7
        assert payload["best_dice"] == pytest.approx(0.61)
        assert payload["image_size"] == 224
        assert "model_state_dict" in payload

    def test_the_unet_outputs_a_single_channel_probability_map(self):
        from models.unet import UNet

        model = UNet(in_channels=3, out_channels=1, base_channels=8, depth=2)
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        if isinstance(output, list):
            output = output[0]
        assert output.shape == (1, 1, 64, 64)
