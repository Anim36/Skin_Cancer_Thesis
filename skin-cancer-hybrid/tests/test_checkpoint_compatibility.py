"""Backward compatibility of the existing V1/V2/V3 checkpoints.

The twelve existing checkpoints must keep loading after the architecture
changes.  This module proves that:

* every checkpoint file is byte-identical to the recorded baseline,
* every checkpoint can be reconstructed into a model whose state dict
  loads with ``strict=True``,
* the reconstructed model runs a forward pass, and
* the reconstructed architecture is the *legacy* one for the old
  checkpoints, not the new decision-A graph.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from models.hybrid_model import build_model_from_checkpoint_payload

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(r"F:\Thesis\_phase1_baseline.json")

EXPECTED_MANIFEST_SHA = (
    "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2"
)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoints() -> list[Path]:
    """The legacy *classifier* checkpoints.

    The ``runs/`` tree also holds the U-Net segmentation checkpoints, which
    are a different model entirely (a 8.7 M-parameter convolutional
    segmentor, not a 7-class classifier) and are rebuilt by
    ``models.unet.UNet`` rather than by
    ``build_model_from_checkpoint_payload``.  This module is about the
    twelve legacy classifier checkpoints, so the U-Net run directories are
    excluded.
    """
    return sorted(
        path
        for path in ROOT.glob("runs/**/*.pth")
        if not any(
            part.startswith("unet_") for part in path.parts
        )
    )


def _baseline() -> dict:
    if not BASELINE.exists():
        pytest.skip("the Phase 1 baseline record is not available")
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def _legacy_checkpoints() -> list[Path]:
    """The classifier checkpoints that the Phase 1 baseline recorded.

    The legacy checks must only look at the checkpoints that already existed
    when the baseline was taken.  The decision-A runs (``hybrid_20261113-*``
    and ``hybrid_20261114-*``) are newer and use a *different* architecture
    (1-D attention after the fusion, EfficientNetV2-L), so asserting that
    every checkpoint is a pre-fusion CBAM / -S model would fail on them by
    design rather than by defect.
    """
    recorded = _baseline()["checkpoints"]

    legacy = []
    for path in _checkpoints():
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        if key in recorded:
            legacy.append(path)
    return sorted(legacy)


class TestTheTwelveCheckpointsAreIntact:
    def test_there_are_exactly_twelve_legacy_checkpoints(self):
        """The twelve baseline checkpoints must still be present.

        Newer runs may add checkpoints; what must not happen is that one of
        the original twelve disappears.
        """
        assert len(_legacy_checkpoints()) == 12, len(_legacy_checkpoints())

    def test_no_checkpoint_changed_since_the_baseline(self):
        baseline = _baseline()
        recorded = baseline["checkpoints"]

        changed = []
        for path in _legacy_checkpoints():
            key = str(path.relative_to(ROOT)).replace("\\", "/")
            if _sha256_of(path) != recorded[key]["sha256"]:
                changed.append(key)

        assert not changed, f"changed checkpoints: {changed}"


class TestTheCheckpointsStillLoad:
    @pytest.mark.parametrize(
        "path", _checkpoints(), ids=lambda p: p.parent.parent.name + "/" + p.name
    )
    def test_the_checkpoint_reconstructs_and_loads_strictly(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)

        model, class_names, num_classes, metadata_dim = (
            build_model_from_checkpoint_payload(payload)
        )

        # ``strict=True`` is the important part: a missing or extra key
        # means the reconstructed graph does not match the stored weights.
        model.load_state_dict(payload["model_state_dict"], strict=True)

        assert num_classes == 7
        assert len(class_names) == 7

        # The hybrid model exposes the pooled feature dimension; the
        # baseline model keeps it on its backbone.
        feature_dim = getattr(model, "feature_dim", None)
        if feature_dim is None:
            feature_dim = model.backbone.feature_dim
        assert feature_dim == 1280

    @pytest.mark.parametrize(
        "path", _checkpoints(), ids=lambda p: p.parent.parent.name + "/" + p.name
    )
    def test_the_reconstructed_model_runs_a_forward_pass(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)

        model, _class_names, _num_classes, metadata_dim = (
            build_model_from_checkpoint_payload(payload)
        )
        model.eval()

        images = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            if metadata_dim > 0:
                logits = model(
                    images,
                    torch.randn(2, metadata_dim),
                    torch.ones(2, dtype=torch.bool),
                )
            else:
                logits = model(images)

        assert logits.shape == (2, 7)
        assert torch.isfinite(logits).all()


class TestTheLegacyArchitectureIsPreserved:
    def test_the_hybrid_checkpoints_rebuild_the_legacy_graph(self):
        """The old checkpoints must not be rebuilt with the new graph."""
        rebuilt = 0
        for path in _legacy_checkpoints():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            stored = payload.get("model_config") or {}
            if stored.get("kind") == "baseline":
                continue

            model, *_rest = build_model_from_checkpoint_payload(payload)

            # The legacy graph: CBAM on the backbone map, before the fusion.
            assert model.attention_apply_on == "features", path.name
            assert model.attention_after_fusion is False, path.name
            assert model.config.architecture_version == 1, path.name
            rebuilt += 1

        assert rebuilt == 8, rebuilt

    def test_the_baseline_checkpoints_rebuild_the_baseline_model(self):
        rebuilt = 0
        for path in _legacy_checkpoints():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            stored = payload.get("model_config") or {}
            if stored.get("kind") != "baseline":
                continue

            model, *_rest = build_model_from_checkpoint_payload(payload)
            model.load_state_dict(payload["model_state_dict"], strict=True)
            rebuilt += 1

        assert rebuilt == 4, rebuilt

    def test_the_backbone_of_the_old_checkpoints_is_still_the_s_variant(self):
        """The old checkpoints are -S models and stay loadable."""
        for path in _legacy_checkpoints():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            stored = payload.get("model_config") or {}
            if stored.get("kind") == "baseline":
                continue
            assert stored["backbone_name"] == "tf_efficientnetv2_s", path.name

    def test_the_decision_a_checkpoints_use_the_new_architecture(self):
        """The newer runs must use the decision-A architecture.

        This is the counterpart of the legacy check: the newer
        decision-A checkpoints keep the 1-D attention after the fusion and
        the EfficientNetV2-L backbone, and they must NOT be rebuilt with
        the legacy pre-fusion graph.
        """
        seen = 0
        for path in _checkpoints():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            stored = payload.get("model_config") or {}
            if stored.get("kind") == "baseline":
                continue
            if int(stored.get("architecture_version", 1)) != 2:
                continue

            model, *_rest = build_model_from_checkpoint_payload(payload)

            assert model.attention_apply_on == "fused_vector", path.name
            assert model.attention_after_fusion is True, path.name
            assert model.config.architecture_version == 2, path.name
            assert stored["backbone_name"] == "tf_efficientnetv2_l.in1k", path.name
            seen += 1

        assert seen > 0, "no decision-A checkpoint was found"


class TestTheArtifactDigests:
    def test_the_audited_manifest_is_unchanged(self):
        manifest = (
            ROOT / "reports" / "dataset_inspection"
            / "master_dataset_manifest_split_v1.1.csv"
        )
        assert _sha256_of(manifest) == EXPECTED_MANIFEST_SHA

    def test_the_internal_holdout_is_unchanged(self):
        baseline = _baseline()
        recorded = baseline["internal_holdout"]["internal_holdout_v1.csv"]
        holdout = ROOT / "data" / "splits" / "internal_holdout_v1.csv"

        assert _sha256_of(holdout) == recorded["sha256"]
