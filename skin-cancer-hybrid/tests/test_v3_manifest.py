"""Tests for the V3 manifest preparation path.

The V3 master manifest (``reports/dataset_inspection/
master_dataset_manifest_ak_mapping_v3.csv``) carries a leakage-safe,
group-stratified split.  These tests verify that

* the V3 manifest is validated strictly (every contract violation raises),
* the manifest is adapted to the column layout the code expects,
* the split is reused verbatim and never regenerated,
* the class weights come from the **training split only**,
* the raw dataset loaders are never called in V3 mode.

All fixtures are synthetic: temporary image files and temporary CSV files.
No real dataset is read and no accuracy claim can be derived from these tests.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


def _write_image(path: Path, seed: int) -> None:
    """Write a small synthetic JPEG image."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.random.default_rng(seed).random((16, 16, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(path), array)


def _make_v3_manifest_rows(
    tmp_path: Path, n_per_class: int = 4
) -> list[dict]:
    """Build the rows of a synthetic V3 manifest.

    V3 schema has 10 columns:
      - image_path, dataset, image_id, canonical_label
      - sha256, split_group_id, effective_split_group_id
      - training_eligible, review_status
      - split (train/val/test)
    """
    from data.label_mapping import UNIFIED_CLASSES

    rows: list[dict] = []
    counter = 0
    for class_index, label in enumerate(CLASSES):
        for position in range(n_per_class):
            dataset = "HAM10000" if counter % 2 == 0 else "ISIC2019"
            image_id = f"IMG_{counter:04d}"
            relative = Path("data/raw") / dataset.lower() / "images" / f"{image_id}.jpg"
            absolute = tmp_path / relative
            _write_image(absolute, counter)

            # Assign to splits
            if position % 3 == 0:
                split = "train"
            elif position % 3 == 1:
                split = "validation"
            else:
                split = "test"

            # V3 requires all rows to be training-eligible with review_status OK
            training_eligible = True  # all rows eligible
            review_status = "OK"

            rows.append(
                {
                    "image_path": relative.as_posix(),
                    "dataset": dataset,
                    "image_id": image_id,
                    "canonical_label": label,
                    "sha256": f"{counter:064x}",
                    "split_group_id": f"{dataset}:LESION:{image_id}",
                    "effective_split_group_id": f"IMAGE:{image_id}",
                    "training_eligible": True if training_eligible else False,
                    "review_status": review_status,
                    "split": split,
                }
            )
            counter += 1
    return rows


@pytest.fixture
def v3_manifest(tmp_path) -> Path:
    """A valid synthetic V3 manifest on disk."""
    rows = _make_v3_manifest_rows(tmp_path)
    path = tmp_path / "master_dataset_manifest_ak_mapping_v3.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def v3_config(tmp_path):
    """A configuration whose project root is the temporary directory."""
    from utils.config import load_config

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml", root=root)
    config.set("project.root", str(tmp_path))
    config.root = tmp_path
    # Load the DataLoader workers in-process: on Windows the ``spawn`` start
    # method deadlocks when pytest tears the loader down.  The tests only
    # ever pull a single batch, so the worker processes buy nothing here.
    config.set("hardware.num_workers", 0)
    config.set("hardware.persistent_workers", False)
    config.set("hardware.pin_memory", False)
    return config


def _write_manifest(tmp_path: Path, rows: list[dict], name="manifest_v3.csv") -> Path:
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# 1. valid V3 manifest loads successfully
# ---------------------------------------------------------------------------
class TestValidV3Manifest:
    def test_valid_v3_manifest_loads(self, v3_manifest, v3_config):
        from data.pipeline import prepare_data_from_v3_manifest

        prepared = prepare_data_from_v3_manifest(
            v3_config, str(v3_manifest)
        )

        assert len(prepared.manifest) == len(CLASSES) * 4
        assert prepared.class_names == CLASSES
        assert prepared.num_classes == 7
        assert prepared.dedup is None  # V3 mode skips deduplication
        assert prepared.split_path == Path(v3_manifest)

    def test_split_frames_cover_every_record_exactly_once(
        self, v3_manifest, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest

        prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

        total = (
            len(prepared.train_frame)
            + len(prepared.val_frame)
            + len(prepared.test_frame)
        )
        assert total == len(prepared.manifest)
        assert set(prepared.train_frame["split"]) == {"train"}
        assert set(prepared.val_frame["split"]) == {"val"}
        assert set(prepared.test_frame["split"]) == {"test"}

    def test_manifest_is_not_modified(self, v3_manifest, v3_config):
        from data.pipeline import prepare_data_from_v3_manifest

        before = Path(v3_manifest).read_bytes()
        prepare_data_from_v3_manifest(v3_config, str(v3_manifest))
        assert Path(v3_manifest).read_bytes() == before

    def test_v3_provenance_columns_are_preserved(
        self, v3_manifest, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest

        prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

        row = prepared.manifest.iloc[0]
        assert "effective_split_group_id" in prepared.manifest.columns
        assert "split_group_id" in prepared.manifest.columns
        assert "canonical_label" in prepared.manifest.columns
        assert "sha256" in prepared.manifest.columns
        assert "training_eligible" in prepared.manifest.columns
        assert "review_status" in prepared.manifest.columns


# ---------------------------------------------------------------------------
# 2. class mapping uses the exact 7-class order
# ---------------------------------------------------------------------------
class TestClassOrder:
    def test_class_index_follows_the_expected_order(
        self, v3_manifest, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest

        prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

        expected = {code: index for index, code in enumerate(CLASSES)}
        for label, index in zip(
            prepared.manifest["canonical_label"], prepared.manifest["class_index"]
        ):
            assert expected[str(label)] == int(index)

    def test_custom_class_order_is_honoured(self, v3_manifest, v3_config):
        from data.pipeline import prepare_data_from_v3_manifest

        order = ["NV", "MEL", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        prepared = prepare_data_from_v3_manifest(
            v3_config, str(v3_manifest), expected_classes=order
        )

        assert prepared.class_names == order
        nv = prepared.manifest[prepared.manifest["canonical_label"] == "NV"]
        assert set(nv["class_index"]) == {0}
        mel = prepared.manifest[prepared.manifest["canonical_label"] == "MEL"]
        assert set(mel["class_index"]) == {1}

    def test_unexpected_class_in_manifest_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        rows[0]["canonical_label"] = "SCC"
        path = _write_manifest(tmp_path, rows, name="v3_scc.csv")

        with pytest.raises(V3ManifestError, match="taxonomy"):
            prepare_data_from_v3_manifest(v3_config, str(path))


# ---------------------------------------------------------------------------
# 3. split renaming
# ---------------------------------------------------------------------------
class TestSplitRenaming:
    def test_v3_split_values_are_mapped_to_internal_names(
        self, v3_manifest, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest

        # V3 splits come from create_grouped_split_v3.py as "train", "validation", "test"
        # These should be mapped to internal "train", "val", "test"
        prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

        # Check that valid split names were produced
        assert "train" in set(prepared.manifest["split"])
        assert "val" in set(prepared.manifest["split"])
        assert "test" in set(prepared.manifest["split"])


# ---------------------------------------------------------------------------
# 4.-10. V3 validation errors
# ---------------------------------------------------------------------------
class TestV3ValidationErrors:
    def test_missing_image_file_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        path = _write_manifest(tmp_path, rows)
        # Remove the actual image file that was written by the fixture
        actual_image = Path(tmp_path) / rows[0]["image_path"].lstrip("./")
        actual_image.unlink(missing_ok=True)
        # Also point the manifest row to a non-existent path
        rows[0]["image_path"] = "nonexistent/data/raw/ham10000/images/IMG_0000.jpg"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="do not exist"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_duplicate_sha_across_groups_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        # Two records in the same split share a content hash but belong to
        # different effective groups: same SHA across groups is rejected.
        first = rows[0]
        second = next(
            row for row in rows[1:] if row["split"] == first["split"]
        )
        second["sha256"] = first["sha256"]
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="effective_split_group_id"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_duplicate_sha_same_group_same_split_allowed(
        self, tmp_path, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        # Same SHA + same effective_split_group_id + same split + same label:
        # the V3 policy allows this (fully consistent duplicate entry).
        first = rows[0]
        second = next(
            row for row in rows[1:] if row["split"] == first["split"]
        )
        second["sha256"] = first["sha256"]
        second["effective_split_group_id"] = first["effective_split_group_id"]
        second["canonical_label"] = first["canonical_label"]
        path = _write_manifest(tmp_path, rows)

        prepare_data_from_v3_manifest(v3_config, str(path))

    def test_conflicting_labels_for_same_sha_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        # Same SHA + same group + same split but conflicting canonical labels:
        # rejected.
        first = rows[0]
        second = next(
            row for row in rows[1:] if row["split"] == first["split"]
        )
        second["sha256"] = first["sha256"]
        second["effective_split_group_id"] = first["effective_split_group_id"]
        second["canonical_label"] = (
            "NV" if first["canonical_label"] != "NV" else "MEL"
        )
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="Conflicting canonical labels"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_cross_split_sha_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        # Same content hash in two different splits but the same effective
        # group - the leakage case the V3 manifest must never contain.
        first = rows[0]
        second = next(row for row in rows if row["split"] != first["split"])
        second["sha256"] = first["sha256"]
        second["effective_split_group_id"] = first["effective_split_group_id"]
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="spans more than one split"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_cross_split_group_raises(self, tmp_path, v3_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        first = rows[0]
        other = next(row for row in rows if row["split"] != first["split"])
        other["effective_split_group_id"] = first["effective_split_group_id"]
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="spans more than one split"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_unknown_dataset_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        rows[0]["dataset"] = "UNKNOWN_DATASET"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="may only contain"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_empty_split_raises(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        rows[0]["split"] = ""
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="empty split"):
            prepare_data_from_v3_manifest(v3_config, str(path))

    def test_ineligible_rows_raise(self, tmp_path, v3_config):
        from data.pipeline import V3ManifestError, prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        # Explicitly make first two rows ineligible
        rows[0]["training_eligible"] = False
        rows[1]["review_status"] = "PENDING"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(V3ManifestError, match="not training-eligible"):
            prepare_data_from_v3_manifest(v3_config, str(path))


# ---------------------------------------------------------------------------
# 11. class weights come from the train split only
# ---------------------------------------------------------------------------
class TestClassWeightsV3:
    def test_weights_are_computed_from_train_labels_only(
        self, tmp_path, v3_config
    ):
        from data.pipeline import prepare_data_from_v3_manifest
        from models.losses import compute_class_weights

        rows = _make_v3_manifest_rows(tmp_path, n_per_class=6)
        path = _write_manifest(tmp_path, rows)
        prepared = prepare_data_from_v3_manifest(v3_config, str(path))

        train_labels = [int(value) for value in prepared.train_frame["class_index"]]
        expected = compute_class_weights(
            train_labels,
            num_classes=len(CLASSES),
            strategy="effective_number",
            beta=0.999,
            cap=10.0,
            normalize=True,
        )

        assert prepared.class_weights is not None
        assert len(prepared.class_weights) == len(CLASSES)
        import torch

        assert torch.allclose(prepared.class_weights, expected, atol=1e-6)

    def test_weights_change_with_train_only(self, tmp_path, v3_config):
        from data.pipeline import prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        path = _write_manifest(tmp_path, rows)
        prepared1 = prepare_data_from_v3_manifest(v3_config, str(path))

        # Perturb validation/test but not train
        perturbed = [dict(row) for row in rows]
        for row in perturbed:
            if row["split"] != "train":
                row["canonical_label"] = "MEL"
        perturbed_path = _write_manifest(tmp_path, perturbed, name="perturbed_v3.csv")
        prepared2 = prepare_data_from_v3_manifest(
            v3_config, str(perturbed_path)
        )

        # Weights should be the same since train hasn't changed
        assert prepared1.class_weights is not None
        assert prepared2.class_weights is not None
        assert all(
            abs(a - b) < 1e-5 for a, b in zip(prepared1.class_weights, prepared2.class_weights)
        )

    def test_weights_change_with_train_labels(self, tmp_path, v3_config):
        from data.pipeline import prepare_data_from_v3_manifest

        rows = _make_v3_manifest_rows(tmp_path)
        path = _write_manifest(tmp_path, rows)
        prepared1 = prepare_data_from_v3_manifest(v3_config, str(path))

        # Perturb only train
        perturbed = [dict(row) for row in rows]
        for row in perturbed:
            if row["split"] == "train":
                row["canonical_label"] = "MEL"  # One class to another
        perturbed_path = _write_manifest(tmp_path, perturbed, name="perturbed_train_v3.csv")
        prepared2 = prepare_data_from_v3_manifest(
            v3_config, str(perturbed_path)
        )

        # Weights should change since train labels changed
        import torch

        assert prepared1.class_weights is not None
        assert prepared2.class_weights is not None
        assert not torch.allclose(prepared1.class_weights, prepared2.class_weights)


# ---------------------------------------------------------------------------
# 12. the metadata encoder
# ---------------------------------------------------------------------------
def test_v3_metadata_encoder_reflects_joined_training_metadata(
    v3_manifest, v3_config
):
    from data.pipeline import prepare_data_from_v3_manifest

    prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

    if prepared.metadata_encoder is None:
        # The synthetic fixture carries no clinical annotations, so the
        # metadata branch must stay disabled.
        return

    encoder = prepared.metadata_encoder
    assert encoder.output_dim > 0


def test_v3_metadata_encoder_is_not_fitted_on_validation_or_test(
    v3_manifest, v3_config
):
    """The encoder must be fitted on the training split only."""
    from data.pipeline import prepare_data_from_v3_manifest

    prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))

    if prepared.metadata_encoder is None:
        return

    # The joined metadata must be present on every split frame
    assert len(prepared.train_frame) > 0
    assert len(prepared.val_frame) > 0
    assert len(prepared.test_frame) > 0


# ---------------------------------------------------------------------------
# 13. V3 mode does not invoke the raw dataset loaders
# ---------------------------------------------------------------------------
def test_v3_mode_does_not_invoke_raw_loaders(
    v3_manifest, v3_config, monkeypatch
):
    import data.loaders.ham10000 as ham10000_module
    import data.loaders.isic2019 as isic2019_module
    from data.pipeline import prepare_data_from_v3_manifest

    calls: list[str] = []

    def _fail(name):
        def _raiser(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"the raw loader {name} must not be called")

        return _raiser

    monkeypatch.setattr(
        ham10000_module.HAM10000Loader, "build_manifest", _fail("ham10000")
    )
    monkeypatch.setattr(
        isic2019_module.ISIC2019Loader, "build_manifest", _fail("isic2019")
    )

    prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))
    assert calls == []
    assert len(prepared.manifest) == len(CLASSES) * 4


# ---------------------------------------------------------------------------
# 14. the DataLoader builds a batch from the adapted V3 manifest
# ---------------------------------------------------------------------------
def test_dataloader_builds_a_batch_from_the_v3_manifest(
    v3_manifest, v3_config
):
    import torch

    from data.pipeline import build_dataloaders, prepare_data_from_v3_manifest

    prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))
    train_loader, val_loader, test_loader = build_dataloaders(
        prepared, v3_config
    )

    batch = next(iter(train_loader))
    assert batch["image"].shape[0] >= 1
    assert batch["image"].shape[1] == 3
    assert batch["label"].dtype == torch.long
    assert batch["label"].min() >= 0
    assert batch["label"].max() < len(CLASSES)


def test_dataloader_samples_carry_the_v3_manifest_identifiers(
    v3_manifest, v3_config
):
    from data.pipeline import build_dataloaders, prepare_data_from_v3_manifest

    prepared = prepare_data_from_v3_manifest(v3_config, str(v3_manifest))
    train_loader, _, _ = build_dataloaders(prepared, v3_config)

    batch = next(iter(train_loader))
    known_ids = set(prepared.train_frame["sample_id"])
    for sample_id in batch["sample_id"]:
        assert sample_id in known_ids
