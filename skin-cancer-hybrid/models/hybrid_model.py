"""The complete hybrid classification model.

Data flow
=========
::

    input image (N, 3, 224, 224)
        |
        |  [optional] U-Net lesion segmentation
        v
    segmented image (N, 3, 224, 224)
        |
        v
    EfficientNetV2-S feature extractor  ->  image features (N, F)
        |
        |  [optional] CBAM attention over the final feature map
        v
    image feature vector (N, F')
        |
        +---------------------------+
        |                           |
        v                           v
    clinical metadata      image feature vector
        |                           |
        v                           |
    MetadataEncoderNetwork          |
        |                           |
        v                           |
    metadata features (N, M)        |
        |                           |
        +-------------+-------------+
                      |
                      v
                FusionLayer  ->  fused features (N, D)
                      |
                      v
              ClassificationHead  ->  logits (N, num_classes)

Segmentation gate
=================
``use_segmentation`` can only be enabled when a **trained** U-Net checkpoint
is supplied. A randomly initialised segmentor would produce meaningless
masks and would silently degrade the pipeline, so the model raises an error
instead of pretending.

Gradient flow
=============
The Grad-CAM implementation needs gradients to flow through the backbone.
When ``use_segmentation`` is enabled the U-Net sits before the backbone.
The U-Net parameters are frozen by default because it is trained separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import CBAM, build_attention
from models.classifier import ClassificationHead, ClassifierConfig
from models.efficientnetv2 import (
    DEFAULT_BACKBONE_NAME,
    BackboneConfig,
    EfficientNetV2Backbone,
)
from models.fusion import FusionLayer
from models.metadata_encoder import MetadataEncoderNetwork, MetadataNetworkConfig
from models.unet import UNet

__all__ = [
    "HybridSkinCancerModel",
    "HybridModelConfig",
    "build_hybrid_model",
    "model_config_to_dict",
    "build_model_from_checkpoint_payload",
]


@dataclass
class HybridModelConfig:
    """Flat configuration of the complete hybrid model."""

    # Backbone
    backbone_name: str = DEFAULT_BACKBONE_NAME
    pretrained: bool = True
    in_channels: int = 3
    drop_rate: float = 0.3
    drop_path_rate: float = 0.1
    global_pool: str = "avg"
    freeze_backbone: bool = False
    unfreeze_last_n_blocks: int = 2

    # Attention
    use_attention: bool = True
    attention_type: str = "vector_channel"
    attention_reduction_ratio: int = 16
    attention_spatial_kernel_size: int = 7
    # Where the attention runs.  Decision A puts it on the *fused vector*
    # ("fused_vector"); "features" is the legacy pre-fusion CBAM position
    # used by the V1/V2/V3 checkpoints.
    attention_apply_on: str = "fused_vector"

    # Metadata
    use_metadata: bool = False
    metadata_dim: int = 0
    metadata_hidden_dims: Sequence[int] = (128, 64)
    metadata_output_dim: int = 64
    metadata_dropout: float = 0.2
    metadata_batch_norm: bool = True
    metadata_activation: str = "gelu"

    # Fusion
    fusion_type: str = "concat"
    fusion_dim: int = 256
    fusion_dropout: float = 0.3

    # Version of the overall architecture.  1 = V1/V2/V3 (CBAM on the
    # backbone map, before the fusion); 2 = the decision-A architecture
    # (1-D channel attention on the concatenated vector, after the fusion).
    # This is the authoritative switch: version 1 always uses the legacy
    # pre-fusion position, version 2 uses the decision-A position.
    architecture_version: int = 2


    # Classifier
    num_classes: int = 7
    head_dims: Sequence[int] = (256, 128)
    head_dropout: float = 0.3
    head_batch_norm: bool = True
    head_activation: str = "gelu"

    # Segmentation
    use_segmentation: bool = False
    unet_checkpoint: str | None = None
    freeze_segmentation: bool = True
    unet_base_channels: int = 32
    unet_depth: int = 4
    # When the segmenter is rebuilt from a checkpoint that carries the
    # segmenter tensors in its own state dict, the U-Net weights do not have
    # to be read from a separate file.  The geometry is still taken from
    # ``unet_base_channels`` / ``unet_depth``; the weights are filled in by
    # the strict state-dict load that follows the construction.
    segmenter_from_state_dict: bool = False
    # Lesion-focused blend (decision D4): the U-Net mask preserves the lesion
    # region and the background is replaced by the per-image mean.
    segmentation_blend: str = "lesion_focused"

    @classmethod
    def from_config(
        cls,
        config: Any,
        num_classes: int | None = None,
    ) -> "HybridModelConfig":
        """Build the flat configuration from the project configuration."""

        def _get(path: str, default: Any) -> Any:
            if hasattr(config, "get"):
                return config.get(path, default)
            if isinstance(config, dict):
                return config.get(path, default)
            return default

        metadata_settings = MetadataNetworkConfig.from_config(config)
        classifier_settings = ClassifierConfig.from_config(config)

        resolved_num_classes = num_classes
        if resolved_num_classes is None:
            resolved_num_classes = int(_get("model.num_classes", 7))

        return cls(
            backbone_name=str(
                _get("backbone.name", DEFAULT_BACKBONE_NAME)
            ),
            pretrained=bool(
                _get("backbone.pretrained", True)
            ),
            in_channels=int(
                _get("backbone.in_channels", 3)
            ),
            drop_rate=float(
                _get("backbone.drop_rate", 0.3)
            ),
            drop_path_rate=float(
                _get("backbone.drop_path_rate", 0.1)
            ),
            global_pool=str(
                _get("backbone.global_pool", "avg")
            ),
            freeze_backbone=bool(
                _get("backbone.freeze_backbone", False)
            ),
            unfreeze_last_n_blocks=int(
                _get("backbone.unfreeze_last_n_blocks", 2)
            ),

            use_attention=bool(
                _get("attention.enabled", True)
            ),
            attention_type=str(
                _get("attention.type", "vector_channel")
            ),
            attention_reduction_ratio=int(
                _get("attention.reduction_ratio", 16)
            ),
            attention_spatial_kernel_size=int(
                _get("attention.spatial_kernel_size", 7)
            ),
            attention_apply_on=str(
                _get("attention.apply_on", "fused_vector")
            ),

            use_metadata=bool(
                _get("metadata_encoder.enabled", True)
            ),
            metadata_dim=int(
                _get("metadata_dim", 0)
            ),
            metadata_hidden_dims=tuple(
                metadata_settings["hidden_dims"]
            ),
            metadata_output_dim=int(
                metadata_settings["output_dim"]
            ),
            metadata_dropout=float(
                metadata_settings["dropout"]
            ),
            metadata_batch_norm=bool(
                metadata_settings["batch_norm"]
            ),
            metadata_activation=str(
                metadata_settings["activation"]
            ),

            fusion_type=str(
                _get("fusion.type", "concat")
            ),
            fusion_dim=int(
                _get("fusion.fusion_dim", 256)
            ),
            fusion_dropout=float(
                _get("fusion.dropout", 0.3)
            ),
            architecture_version=int(
                _get("hybrid.architecture_version", 2)
            ),

            num_classes=int(resolved_num_classes),
            head_dims=tuple(
                classifier_settings["head_dims"]
            ),
            head_dropout=float(
                classifier_settings["dropout"]
            ),
            head_batch_norm=bool(
                classifier_settings["batch_norm"]
            ),
            head_activation=str(
                classifier_settings["activation"]
            ),

            use_segmentation=bool(
                _get("hybrid.use_segmentation", False)
            ),
            unet_checkpoint=_get(
                "hybrid.unet_checkpoint", None
            ),
            freeze_segmentation=True,
            unet_base_channels=int(
                _get("segmentation.base_channels", 32)
            ),
            unet_depth=int(
                _get("segmentation.depth", 4)
            ),
        )


class HybridSkinCancerModel(nn.Module):
    """The complete explainable hybrid classifier."""

    def __init__(
        self,
        config: HybridModelConfig | None = None,
    ) -> None:
        super().__init__()

        self.config = config or HybridModelConfig()

        # --------------------------------------------------------------
        # Backbone
        # --------------------------------------------------------------
        self.backbone = EfficientNetV2Backbone(
            BackboneConfig(
                name=self.config.backbone_name,
                pretrained=self.config.pretrained,
                in_channels=self.config.in_channels,
                num_classes=0,
                drop_rate=self.config.drop_rate,
                drop_path_rate=self.config.drop_path_rate,
                global_pool=self.config.global_pool,
                freeze_backbone=self.config.freeze_backbone,
                unfreeze_last_n_blocks=(
                    self.config.unfreeze_last_n_blocks
                ),
            )
        )

        self.feature_dim = self.backbone.feature_dim

        # --------------------------------------------------------------
        # Attention
        # --------------------------------------------------------------
        # Decision A: the attention runs AFTER the fusion, on the 1-D
        # concatenated vector.  The 2-D CBAM is left untouched and is only
        # used by the legacy pre-fusion path (``attention.apply_on:
        # features``) that the V1/V2/V3 checkpoints were trained with.
        self.attention: nn.Module | None = None
        # The attention position is decided here, but the module itself can
        # only be built once the fusion dimension is known, because the
        # decision-A attention operates on the *concatenated* vector
        # (image_dim + metadata_dim).  It is therefore built further down,
        # after the fusion layer.
        #
        # ``architecture_version`` is the authoritative switch for the final
        # architecture: version 1 is the legacy pre-fusion CBAM graph of the
        # V1/V2/V3 checkpoints and version 2 is the decision-A post-fusion
        # 1-D attention graph.  ``attention_apply_on`` may override it, but
        # it may never contradict it - a contradiction is rejected by
        # ``_validate_configuration``.
        if self.config.architecture_version == 1:
            self.attention_apply_on = "features"
        else:
            self.attention_apply_on = (
                self.config.attention_apply_on or "fused_vector"
            ).lower()

        self.attention_after_fusion = self.attention_apply_on == "fused_vector"

        # -- configuration validation ------------------------------------
        # Every advertised setting is validated here, at construction time.
        # A configuration that would fail later during the forward pass is a
        # configuration that must not be accepted silently.
        self._validate_configuration()

        if self.config.use_attention and not self.attention_after_fusion:
            # Legacy position: 2-D attention on the backbone feature map.
            self.attention = build_attention(
                self.feature_dim,
                attention_type=self.config.attention_type,
                reduction_ratio=(
                    self.config.attention_reduction_ratio
                ),
                spatial_kernel_size=(
                    self.config.attention_spatial_kernel_size
                ),
            )

        self.attention_feature_dim = self.feature_dim



        # --------------------------------------------------------------
        # Metadata encoder
        # --------------------------------------------------------------
        self.metadata_encoder: MetadataEncoderNetwork | None = None

        metadata_dim = 0

        if (
            self.config.use_metadata
            and self.config.metadata_dim > 0
        ):
            self.metadata_encoder = MetadataEncoderNetwork(
                input_dim=self.config.metadata_dim,
                hidden_dims=self.config.metadata_hidden_dims,
                output_dim=self.config.metadata_output_dim,
                dropout=self.config.metadata_dropout,
                batch_norm=self.config.metadata_batch_norm,
                activation=self.config.metadata_activation,
            )

            metadata_dim = self.config.metadata_output_dim

        self.metadata_feature_dim = metadata_dim

        # --------------------------------------------------------------
        # Fusion
        # --------------------------------------------------------------
        # Decision A: the fusion is a 1-D concatenation of the image feature
        # vector and the metadata feature vector.  The attention that follows
        # operates on the concatenated vector itself.
        self.fusion = FusionLayer(
            image_dim=self.feature_dim,
            metadata_dim=metadata_dim,
            fusion_dim=self.config.fusion_dim,
            fusion_type=self.config.fusion_type,
            dropout=self.config.fusion_dropout,
        )

        # --------------------------------------------------------------
        # Attention after the fusion (decision A)
        # --------------------------------------------------------------
        if self.config.use_attention and self.attention_after_fusion:
            # The vector length is image_dim + metadata_dim, i.e. the full
            # concatenated signal.  Building the attention here (rather
            # than before the fusion) is what makes "attention after
            # fusion" possible at all.
            self.attention = build_attention(
                self.fusion.concatenated_dim,
                attention_type=self.config.attention_type,
                reduction_ratio=(
                    self.config.attention_reduction_ratio
                ),
                vector_dim=self.fusion.concatenated_dim,
            )
            self.attention_feature_dim = self.fusion.concatenated_dim

        # --------------------------------------------------------------
        # Classification head
        # --------------------------------------------------------------
        self.classifier = ClassificationHead(
            in_dim=self.config.fusion_dim,
            num_classes=self.config.num_classes,
            hidden_dims=self.config.head_dims,
            dropout=self.config.head_dropout,
            batch_norm=self.config.head_batch_norm,
            activation=self.config.head_activation,
        )

        # --------------------------------------------------------------
        # Segmentation
        # --------------------------------------------------------------
        self.segmenter: UNet | None = None

        if self.config.use_segmentation:
            self.segmenter = self._build_segmenter()

    # ------------------------------------------------------------------
    def _validate_configuration(self) -> None:
        """Reject a configuration that cannot be executed.

        Every advertised setting is checked here, at construction time, so a
        configuration that would fail during the forward pass is never
        accepted silently.

        Raises
        ------
        ValueError
            If the configuration is internally inconsistent or names an
            unsupported mode.
        """
        # -- attention position -----------------------------------------
        if self.attention_apply_on not in {"fused_vector", "features"}:
            raise ValueError(
                f"Unknown attention position {self.attention_apply_on!r}. "
                "Expected one of: fused_vector, features."
            )

        # The legacy position applies a 2-D attention to the backbone map,
        # so it only works with the 2-D attention modules.
        if (
            self.config.use_attention
            and not self.attention_after_fusion
            and self.config.attention_type not in {"cbam", "channel", "spatial"}
        ):
            raise ValueError(
                f"attention_type={self.config.attention_type!r} is a 1-D "
                "module and cannot be applied to the 4-D backbone feature "
                "map. Use attention.apply_on='fused_vector' for the 1-D "
                "attention, or one of 'cbam', 'channel', 'spatial' with "
                "attention.apply_on='features'."
            )

        # -- fusion type ------------------------------------------------
        if self.config.fusion_type not in {
            "concat",
            "concat_gated",
            "gated",
            "attention",
        }:
            raise ValueError(
                f"Unknown fusion type {self.config.fusion_type!r}. Expected "
                "one of: concat, concat_gated, gated, attention."
            )

        # -- segmentation blend -----------------------------------------
        blend = (self.config.segmentation_blend or "lesion_focused").lower()
        if blend not in {"lesion_focused", "mask", "mean", "none"}:
            raise ValueError(
                f"Unknown segmentation blend {blend!r}. Expected one of: "
                "lesion_focused, mask, mean, none."
            )

        # -- architecture version ---------------------------------------
        if self.config.architecture_version not in {1, 2}:
            raise ValueError(
                f"Unknown architecture_version "
                f"{self.config.architecture_version!r}. Expected 1 (the "
                "V1/V2/V3 pre-fusion CBAM architecture) or 2 (the decision-A "
                "post-fusion 1-D attention architecture)."
            )

        # Version 1 is the legacy architecture: CBAM on the backbone map,
        # before the fusion.  It must not be combined with the decision-A
        # position, or the stored weights would not match the graph.
        if (
            self.config.architecture_version == 1
            and self.attention_after_fusion
        ):
            raise ValueError(
                "architecture_version=1 is the legacy pre-fusion CBAM "
                "architecture and requires attention.apply_on='features'. "
                "Use architecture_version=2 with 'fused_vector' for the "
                "decision-A architecture."
            )

    # ------------------------------------------------------------------
    # Segmentation builder
    # ------------------------------------------------------------------

    def _build_segmenter(self) -> UNet:
        """Instantiate the U-Net and load a trained checkpoint.

        Two sources of the segmenter weights are supported:

        * an external U-Net checkpoint (``hybrid.unet_checkpoint``), and
        * the segmenter tensors that the *classifier* checkpoint carries
          itself (``segmenter_from_state_dict=True``).

        The second case matters because the classifier checkpoint stores the
        full architecture configuration but deliberately strips the
        machine-specific checkpoint **path**.  The U-Net weights are frozen
        during classifier training, so the segmenter tensors inside the
        classifier checkpoint are byte-identical to the trained U-Net
        checkpoint; rebuilding the U-Net geometry from the stored
        ``unet_base_channels`` / ``unet_depth`` and then loading the
        classifier state dict strictly therefore reproduces the trained
        model exactly, without depending on an external file that may not
        exist on the evaluating machine.
        """

        checkpoint = self.config.unet_checkpoint

        if not checkpoint and not self.config.segmenter_from_state_dict:
            raise RuntimeError(
                "use_segmentation=True requires a trained U-Net "
                "checkpoint (hybrid.unet_checkpoint). Train one with "
                "python training/train_unet.py first, or disable "
                "segmentation for a controlled ablation."
            )

        unet = UNet(
            in_channels=self.config.in_channels,
            out_channels=1,
            base_channels=self.config.unet_base_channels,
            depth=self.config.unet_depth,
        )

        if not checkpoint:
            # The weights arrive with the classifier's own state dict, which
            # is loaded strictly right after construction.
            if self.config.freeze_segmentation:
                for parameter in unet.parameters():
                    parameter.requires_grad = False

                unet.eval()

            return unet

        path = Path(checkpoint)

        if not path.exists():
            raise RuntimeError(
                f"U-Net checkpoint not found: {path}. "
                "Train the segmentation model first with: "
                "python training/train_unet.py"
            )

        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        state_dict = payload.get(
            "model_state_dict",
            payload.get("state_dict", payload),
        )

        if not isinstance(state_dict, dict):
            raise RuntimeError(
                f"Checkpoint {path} does not contain "
                "a recognisable state dict."
            )

        unet.load_state_dict(state_dict, strict=True)

        if self.config.freeze_segmentation:
            for parameter in unet.parameters():
                parameter.requires_grad = False

            unet.eval()

        return unet

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------
    def segment(
        self,
        images: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Run the U-Net segmentor and return a binary lesion mask."""

        if self.segmenter is None:
            raise RuntimeError(
                "Segmentation is not enabled on this model. "
                "Build it with use_segmentation=True and a trained "
                "U-Net checkpoint."
            )

        was_training = self.segmenter.training

        self.segmenter.eval()

        with torch.no_grad():
            logits = self.segmenter(images)

        if was_training:
            self.segmenter.train()

        if isinstance(logits, list):
            logits = logits[0]

        return (
            torch.sigmoid(logits) >= threshold
        ).float()

    def apply_segmentation(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Blend the lesion region with the background (decision D4).

        The *lesion-focused blend* keeps the lesion region exactly as it is
        and replaces the surrounding background with the **per-image mean**
        of that same image.

        Why the per-image mean
        ---------------------
        The previous implementation filled the background with the constant
        ``0.2``.  That value is meaningless in normalised space: after the
        ImageNet normalisation the pixel distribution is centred on zero, so
        a constant fill injects a fixed, highly artificial signal into the
        background and shifts the statistics the backbone sees.  Replacing the
        background with the per-image mean instead **removes** the
        background content (hair, rulers, skin texture, vignetting) while
        keeping the image on its own scale, which is what a
        lesion-focused representation should do.

        Parameters
        ----------
        images:
            ``(N, C, H, W)`` normalised image batch.
        mask:
            ``(N, 1, H, W)`` or ``(N, H, W)`` lesion probability map.  When
            ``None`` the model's U-Net segmenter produces it.

        Returns
        -------
        torch.Tensor
            The blended image batch with the **same shape** as the input; the
            224x224 geometry is preserved.
        """

        if self.segmenter is None and mask is None:
            return images

        if mask is None:
            mask = self.segment(images)

        mask = mask.to(images.dtype)

        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

        if mask.shape[-2:] != images.shape[-2:]:
            mask = F.interpolate(
                mask, size=images.shape[-2:], mode="bilinear", align_corners=False
            )

        # The per-image mean is computed over the spatial axes only, so each
        # channel keeps its own mean.  It is then broadcast over the grid.
        per_image_mean = images.mean(dim=(2, 3), keepdim=True)

        blend = (self.config.segmentation_blend or "lesion_focused").lower()

        if blend == "lesion_focused":
            # Decision D4: the lesion is preserved and the background is
            # replaced by the per-image mean.
            return (
                images * mask
                + per_image_mean * (1.0 - mask)
            )

        if blend == "mask":
            # The lesion is preserved and the background is set to zero.
            # This is the historical behaviour; it is kept so that the
            # older experiments remain reproducible.
            return images * mask

        if blend == "mean":
            # The lesion is preserved and the background is replaced by the
            # mean colour of the *lesion region itself* (per channel).
            #
            # The previous implementation was
            # ``images * mask + images * (1 - mask)``, which is algebraically
            # identical to ``images`` and therefore to the ``none`` blend:
            # the mode had no effect at all while still appearing in the
            # configuration.  The definition below is distinct from every
            # other mode:
            #
            #   none             -> the image is untouched
            #   mask             -> lesion kept, background zeroed
            #   lesion_focused   -> lesion kept, background = whole-image mean
            #   mean             -> lesion kept, background = lesion mean
            #
            # The lesion mean removes *all* background structure while also
            # flattening the lesion's own texture, so the backbone sees the
            # lesion's average colour as a flat foreground.  It is a
            # deliberately stronger variant of ``lesion_focused`` and is the
            # mode used for the "mean" ablation cell.
            mask_area = mask.sum(dim=(2, 3), keepdim=True)
            lesion_mean = (images * mask).sum(dim=(2, 3), keepdim=True) / (
                mask_area + 1e-6
            )
            # An empty mask would leave the lesion mean undefined; the
            # whole-image mean is used instead so that the output stays
            # finite and informative rather than collapsing to zero.
            lesion_mean = torch.where(
                mask_area > 0, lesion_mean, per_image_mean
            )
            return (
                images * mask
                + lesion_mean * (1.0 - mask)
            )

        if blend == "none":
            # The segmentation is computed but not applied.
            return images

        raise ValueError(
            f"Unknown segmentation blend {blend!r}. Expected one of: "
            "lesion_focused, mask, mean, none."
        )


    # ------------------------------------------------------------------
    # Image feature extraction
    # ------------------------------------------------------------------
    def extract_image_features(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Extract image features with a single backbone pass.

        In the legacy path the 2-D attention operates on the 4-D spatial
        feature map (N, C, H, W), followed by global average pooling.  In the
        decision-A path the attention runs on the *fused vector* instead, so
        the backbone map is simply pooled here and the attention is applied
        later, after the concatenation.

        Returns
        -------
        torch.Tensor
            Image feature vector with shape (N, C).
        """

        # No attention, or the attention runs on the fused vector rather than
        # on the backbone map: use the normal backbone feature extraction.
        if self.attention is None or self.attention_after_fusion:
            return self.backbone.forward_features(images)

        # Current attention modules require spatial feature maps.
        if self.config.attention_apply_on != "features":
            raise ValueError(
                "Attention currently supports "
                "attention_apply_on='features' only. "
                "The attention modules require 4-D spatial feature maps."
            )

        # Single backbone pass.
        feature_map = self.backbone.model.forward_features(images)

        if feature_map.ndim != 4:
            raise RuntimeError(
                "Expected a 4-D spatial feature map (N, C, H, W), "
                f"but received shape {tuple(feature_map.shape)}."
            )

        # Apply CBAM, ChannelAttention, or SpatialAttention.
        attended_features = self.attention(feature_map)

        if attended_features.ndim != 4:
            raise RuntimeError(
                "Attention module must return a 4-D feature map "
                "(N, C, H, W), but received shape "
                f"{tuple(attended_features.shape)}."
            )

        # Global Average Pooling: (N, C, H, W) -> (N, C).
        image_features = attended_features.mean(dim=(2, 3))

        return image_features

    def extract_feature_map(self, images: torch.Tensor) -> torch.Tensor:
        """Return the raw 4-D backbone feature map ``(N, C, H, W)``.

        This is the Grad-CAM target under decision A: the attention now runs
        on the 1-D fused vector, so the backbone feature map is the only 4-D
        tensor left in the forward path, and it is the only one that can
        produce a genuine spatial heatmap.
        """
        feature_map = self.backbone.model.forward_features(images)
        if feature_map.ndim != 4:
            raise RuntimeError(
                "Expected a 4-D spatial feature map (N, C, H, W), "
                f"but received shape {tuple(feature_map.shape)}."
            )
        return feature_map

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor | None = None,
        has_metadata: torch.Tensor | None = None,
        apply_segmentation: bool | None = None,
    ) -> torch.Tensor:
        """Run the full pipeline and return class logits."""

        use_segmentation = (
            self.config.use_segmentation
            if apply_segmentation is None
            else apply_segmentation
        )

        if use_segmentation:
            if self.segmenter is None:
                raise RuntimeError(
                    "Segmentation was requested, but this model "
                    "does not have a trained U-Net segmenter."
                )

            images = self.apply_segmentation(images)

        # Metadata branch.
        metadata_features = None

        if self.metadata_encoder is not None:
            if metadata is None:
                metadata = torch.zeros(
                    images.shape[0],
                    self.config.metadata_dim,
                    dtype=images.dtype,
                    device=images.device,
                )

            metadata_features = self.metadata_encoder(
                metadata,
                has_metadata,
            )

        if self.attention_after_fusion:
            # -- decision A: fuse first (1-D concatenation), then apply the
            # 1-D feature/channel attention to the concatenated vector.
            image_features = self.extract_image_features(images)

            # Feature fusion: F_fused = Concatenate(F_img, F_meta).
            concatenated = self.fusion.forward_concat(
                image_features,
                metadata_features,
            )

            # Attention after the fusion.  This is a 1-D channel attention;
            # the 2-D CBAM is deliberately not used here because a vector
            # has no spatial axis.
            if self.attention is not None:
                concatenated = self.attention(concatenated)

            # Project the attended vector down to the fusion dimension.
            fused = self.fusion.forward_from_concatenated(concatenated)
        else:
            # -- legacy path: attention on the backbone feature map, then a
            # 1-D fusion.  This is the path the V1/V2/V3 checkpoints use.
            image_features = self.extract_image_features(images)
            fused = self.fusion(
                image_features,
                metadata_features,
            )

        # Classification.
        logits = self.classifier(fused)

        return logits

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_proba(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor | None = None,
        has_metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return softmax class probabilities."""

        logits = self.forward(
            images,
            metadata,
            has_metadata,
        )

        return F.softmax(logits, dim=1)

    # ------------------------------------------------------------------
    # Optimizer parameter groups
    # ------------------------------------------------------------------
    def parameter_groups(
        self,
        lr_backbone: float,
        lr_head: float,
    ) -> list[dict[str, Any]]:
        """Split trainable parameters into backbone and head groups.

        Frozen parameters are excluded from the optimizer.
        The segmentation module is excluded because it is trained
        separately and frozen in the hybrid model.
        """

        backbone_groups = self.backbone.parameter_groups(
            lr_backbone,
            lr_head,
        )

        # Keep only trainable backbone parameters.
        groups = []

        for group in backbone_groups:
            trainable_parameters = [
                parameter
                for parameter in group["params"]
                if parameter.requires_grad
            ]

            if trainable_parameters:
                groups.append({
                    **group,
                    "params": trainable_parameters,
                })

        # Collect trainable head parameters.
        head_parameters: list[nn.Parameter] = []

        for module in (
            self.attention,
            self.fusion,
            self.classifier,
            self.metadata_encoder,
        ):
            if module is None:
                continue

            head_parameters.extend(
                parameter
                for parameter in module.parameters()
                if parameter.requires_grad
            )

        if head_parameters:
            groups.append({
                "params": head_parameters,
                "lr": lr_head,
                "name": "head",
            })

        return groups

    # ------------------------------------------------------------------
    # Grad-CAM
    # ------------------------------------------------------------------
    def gradcam_target_layer(self) -> nn.Module | None:
        """Return the recommended Grad-CAM target layer.

        Under decision A the attention is a 1-D module, so it cannot be the
        Grad-CAM target: a 1-D vector produces a uniform heatmap.  The
        backbone's last convolution is used instead, which yields a genuine
        spatial explanation.
        """

        if (
            self.attention is not None
            and not self.attention_after_fusion
            and self.config.attention_apply_on == "features"
        ):
            return self.attention

        return self.backbone.get_last_conv_module()


# ----------------------------------------------------------------------
# Model builder
# ----------------------------------------------------------------------
def build_hybrid_model(
    config: Any,
    num_classes: int,
    overrides: Mapping[str, Any] | None = None,
) -> HybridSkinCancerModel:
    """Build the hybrid model from project configuration."""

    model_config = HybridModelConfig.from_config(
        config,
        num_classes=num_classes,
    )

    if overrides:
        for key, value in overrides.items():
            if hasattr(model_config, key):
                setattr(model_config, key, value)
            else:
                raise KeyError(
                    f"Unknown model configuration field {key!r}"
                )

    return HybridSkinCancerModel(model_config)


# ----------------------------------------------------------------------
# Configuration serialization
# ----------------------------------------------------------------------
def model_config_to_dict(
    model_config: HybridModelConfig,
) -> dict[str, Any]:
    """Serialise HybridModelConfig to a plain dictionary."""

    from dataclasses import asdict

    data = asdict(model_config)

    # Checkpoint paths are machine-specific.
    data["unet_checkpoint"] = None

    return data


# ----------------------------------------------------------------------
# Baseline checkpoint reconstruction
# ----------------------------------------------------------------------
def _build_baseline_model_from_settings(
    settings: Mapping[str, Any],
    num_classes: int,
) -> nn.Module:
    """Rebuild the baseline model (backbone + classification head)."""

    from models.classifier import build_classifier_head
    from models.efficientnetv2 import (
        DEFAULT_BACKBONE_NAME,
        BackboneConfig,
        EfficientNetV2Backbone,
    )

    backbone_config = BackboneConfig(
        name=str(
            settings.get(
                "backbone_name",
                DEFAULT_BACKBONE_NAME,
            )
        ),
        pretrained=False,
        num_classes=0,
        drop_rate=float(
            settings.get("drop_rate", 0.3)
        ),
        drop_path_rate=float(
            settings.get("drop_path_rate", 0.1)
        ),
        global_pool=str(
            settings.get("global_pool", "avg")
        ),
        freeze_backbone=bool(
            settings.get("freeze_backbone", False)
        ),
        unfreeze_last_n_blocks=int(
            settings.get("unfreeze_last_n_blocks", 2)
        ),
    )

    backbone = EfficientNetV2Backbone(backbone_config)

    head = build_classifier_head(
        in_dim=backbone.feature_dim,
        num_classes=num_classes,
        config={
            "head_dims": list(
                settings.get(
                    "head_dims",
                    [256, 128],
                )
            ),
            "dropout": float(
                settings.get("head_dropout", 0.3)
            ),
            "batch_norm": bool(
                settings.get("head_batch_norm", True)
            ),
            "activation": str(
                settings.get("head_activation", "gelu")
            ),
        },
    )

    class BaselineModel(nn.Module):
        """The architecture used by train_baseline.py."""

        def __init__(self) -> None:
            super().__init__()

            self.backbone = backbone
            self.head = head
            self.metadata_dim = 0

        def forward(
            self,
            images,
            metadata=None,
            has_metadata=None,
        ):
            features = self.backbone.forward_features(images)
            return self.head(features)

    return BaselineModel()


# ----------------------------------------------------------------------
# Checkpoint reconstruction
# ----------------------------------------------------------------------
def build_model_from_checkpoint_payload(
    payload: Mapping[str, Any],
    config: Any | None = None,
) -> tuple[HybridSkinCancerModel, list[str], int, int]:
    """Rebuild the exact model architecture stored in a checkpoint."""

    class_names = list(
        payload.get("class_names") or []
    )

    num_classes = int(
        payload.get(
            "num_classes",
            len(class_names) or 7,
        )
    )

    metadata_dim = int(
        payload.get("metadata_dim", 0)
    )

    stored = payload.get("model_config")

    if isinstance(stored, Mapping):
        settings = dict(stored)

        kind = str(
            settings.pop("kind", "hybrid")
        )

        if kind == "baseline":
            model = _build_baseline_model_from_settings(
                settings,
                num_classes,
            )

            model.load_state_dict(
                payload["model_state_dict"],
                strict=True,
            )

            model.eval()

            return (
                model,
                class_names,
                num_classes,
                metadata_dim,
            )

        model_config = HybridModelConfig(**settings)
        model_config = HybridModelConfig(**settings)

        # -- legacy checkpoints ----------------------------------------
        # The V1/V2/V3 checkpoints predate ``architecture_version``.  They
        # were all trained with the legacy graph: CBAM on the backbone
        # feature map, *before* the fusion.  The version is therefore
        # inferred from the stored attention position, so that an old
        # checkpoint is rebuilt with the graph it was actually trained
        # with instead of the current default.
        if "architecture_version" not in settings:
            stored_apply_on = str(
                settings.get("attention_apply_on", "features")
            ).lower()
            model_config.architecture_version = (
                1 if stored_apply_on == "features" else 2
            )


        # Class count comes from the checkpoint.
        model_config.num_classes = num_classes

        # Metadata dimension comes from the checkpoint.
        model_config.metadata_dim = metadata_dim
        model_config.use_metadata = metadata_dim > 0

        # Trained weights replace ImageNet initialisation.
        model_config.pretrained = False

        # -- the segmenter -------------------------------------------
        # ``model_config_to_dict`` strips the machine-specific U-Net
        # checkpoint path on purpose, so a segmentation-enabled checkpoint
        # stores ``use_segmentation=True`` together with a ``None``
        # checkpoint path.  Rebuilding the U-Net from an external file is
        # then impossible, but it is also unnecessary: the classifier
        # checkpoint carries the segmenter's own tensors, and because the
        # U-Net is frozen during classifier training they are identical to
        # the trained U-Net checkpoint.  The geometry comes from the stored
        # ``unet_base_channels`` / ``unet_depth`` and the weights from the
        # strict state-dict load below.
        if (
            model_config.use_segmentation
            and not model_config.unet_checkpoint
        ):
            state_dict = payload.get("model_state_dict", {})
            has_segmenter_tensors = any(
                str(key).startswith("segmenter.")
                for key in state_dict
            )
            if has_segmenter_tensors:
                model_config.segmenter_from_state_dict = True

    else:
        if config is None:
            raise ValueError(
                "The checkpoint does not contain a "
                "'model_config' entry, so the architecture "
                "cannot be rebuilt. Pass the training "
                "configuration explicitly."
            )

        model_config = HybridModelConfig.from_config(
            config,
            num_classes=num_classes,
        )

        model_config.metadata_dim = metadata_dim
        model_config.use_metadata = metadata_dim > 0
        model_config.pretrained = False

    model = HybridSkinCancerModel(model_config)

    model.load_state_dict(
        payload["model_state_dict"],
        strict=True,
    )

    model.eval()

    return (
        model,
        class_names,
        num_classes,
        metadata_dim,
    )