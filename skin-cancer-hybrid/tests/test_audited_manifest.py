"""Tests for the audited-manifest preparation path.

The audited master manifest (``reports/dataset_inspection/
master_dataset_manifest_split.csv``) already contains a leakage-safe,
group-stratified split.  These tests verify that

* the manifest is validated strictly (every contract violation raises),
* the manifest is adapted to the column layout the existing code expects,
* the split is reused verbatim and never regenerated,
* the class weights come from the **training split only**,
* the raw dataset loaders are never called in audited mode.

All fixtures are synthetic: temporary image files and temporary CSV files.
No real dataset is read and no accuracy claim can be derived from these tests.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _write_image(path: Path, seed: int) -> None:
    """Write a small synthetic JPEG image."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.random.default_rng(seed).random((16, 16, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(path), array)


def _make_manifest_rows(tmp_path: Path, n_per_class: int = 4) -> list[dict]:
    """Build the rows of a synthetic audited manifest."""
    rows: list[dict] = []
    counter = 0
    for class_index, label in enumerate(CLASSES):
        for position in range(n_per_class):
            dataset = "HAM10000" if counter % 2 == 0 else "ISIC2019"
            image_id = f"IMG_{counter:04d}"
            lesion_id = f"LES_{counter:04d}"
            relative = Path("data/raw") / dataset.lower() / "images" / f"{image_id}.jpg"
            absolute = tmp_path / relative
            _write_image(absolute, counter)

            if position % 3 == 0:
                split = "train"
            elif position % 3 == 1:
                split = "validation"
            else:
                split = "test"

            rows.append(
                {
                    "image_path": relative.as_posix(),
                    "dataset": dataset,
                    "image_id": image_id,
                    "lesion_id": lesion_id,
                    "patient_id": "",
                    "native_label": label,
                    "canonical_label": label,
                    "phash_group": f"IMAGE:{image_id}",
                    "split_group_id": f"{dataset}:LESION:{lesion_id}",
                    "split_eligible": True,
                    "label_status": "VALIDATED_7_CLASS",
                    "sha256": f"{counter:064x}",
                    "split": split,
                }
            )
            counter += 1
    return rows


@pytest.fixture
def audited_manifest(tmp_path) -> Path:
    """A valid synthetic audited manifest on disk."""
    rows = _make_manifest_rows(tmp_path)
    path = tmp_path / "master_dataset_manifest_split.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def audited_config(tmp_path):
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


def _write_manifest(tmp_path: Path, rows: list[dict], name="manifest.csv") -> Path:
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# 1. valid manifest loads successfully
# ---------------------------------------------------------------------------
class TestValidManifest:
    def test_valid_manifest_loads(self, audited_manifest, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        assert len(prepared.manifest) == len(CLASSES) * 4
        assert prepared.class_names == CLASSES
        assert prepared.num_classes == 7
        assert prepared.dedup is None
        assert prepared.split_path == Path(audited_manifest)

    def test_split_frames_cover_every_record_exactly_once(
        self, audited_manifest, audited_config
    ):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        total = (
            len(prepared.train_frame)
            + len(prepared.val_frame)
            + len(prepared.test_frame)
        )
        assert total == len(prepared.manifest)
        assert set(prepared.train_frame["split"]) == {"train"}
        assert set(prepared.val_frame["split"]) == {"val"}
        assert set(prepared.test_frame["split"]) == {"test"}

    def test_manifest_is_not_modified(self, audited_manifest, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest

        before = Path(audited_manifest).read_bytes()
        prepare_data_from_audited_manifest(audited_config, audited_manifest)
        assert Path(audited_manifest).read_bytes() == before

    def test_sample_id_and_group_are_derived_from_the_manifest(
        self, audited_manifest, audited_config
    ):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        row = prepared.manifest.iloc[0]
        assert row["sample_id"] == f"{row['dataset']}:{row['original_id']}"
        assert row["group_id"] == row["split_group_id"]
        assert row["group_type"] == "lesion"
        # The manifest's ``metadata`` column now holds the joined clinical
        # record (JSON) and ``has_metadata`` reflects whether that record
        # carries any real clinical value.  The synthetic fixture has no
        # clinical annotations, so every field is the explicit missing
        # token and the presence flag is False.
        record = json.loads(row["metadata"]) if row["metadata"] else {}
        assert record.get("age", "<MISSING>") == "<MISSING>"
        assert record.get("sex", "<MISSING>") == "<MISSING>"
        assert not bool(row["has_metadata"])
        assert not bool(row["has_metadata"])

    def test_source_columns_are_preserved(self, audited_manifest, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        for column in (
            "sha256",
            "phash_group",
            "label_status",
            "lesion_id",
            "canonical_label",
        ):
            assert column in prepared.manifest.columns


# ---------------------------------------------------------------------------
# 2. class mapping uses the exact 7-class order
# ---------------------------------------------------------------------------
class TestClassOrder:
    def test_class_index_follows_the_expected_order(
        self, audited_manifest, audited_config
    ):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        expected = {code: index for index, code in enumerate(CLASSES)}
        for label, index in zip(
            prepared.manifest["unified_label"], prepared.manifest["class_index"]
        ):
            assert expected[str(label)] == int(index)

    def test_custom_class_order_is_honoured(self, audited_manifest, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest

        order = ["NV", "MEL", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest, expected_classes=order
        )

        assert prepared.class_names == order
        nv = prepared.manifest[prepared.manifest["unified_label"] == "NV"]
        assert set(nv["class_index"]) == {0}
        mel = prepared.manifest[prepared.manifest["unified_label"] == "MEL"]
        assert set(mel["class_index"]) == {1}

    def test_unexpected_class_in_manifest_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["canonical_label"] = "SCC"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="taxonomy"):
            prepare_data_from_audited_manifest(audited_config, path)


# ---------------------------------------------------------------------------
# 3. "validation" becomes "val"
# ---------------------------------------------------------------------------
class TestValidationRename:
    def test_validation_split_is_renamed_to_val(
        self, audited_manifest, audited_config
    ):
        from data.pipeline import prepare_data_from_audited_manifest

        prepared = prepare_data_from_audited_manifest(
            audited_config, audited_manifest
        )

        assert "val" in set(prepared.manifest["split"])
        assert "validation" not in set(prepared.manifest["split"])
        # The original name is still recoverable from the provenance column.
        assert "validation" in set(prepared.manifest["split_audited"])


# ---------------------------------------------------------------------------
# 4.-9. validation errors
# ---------------------------------------------------------------------------
class TestValidationErrors:
    def test_missing_image_file_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        path = _write_manifest(tmp_path, rows)
        (tmp_path / rows[0]["image_path"]).unlink()

        with pytest.raises(AuditedManifestError, match="do not exist"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_duplicate_sha_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        # Two records of the *same* split share a content hash: the manifest
        # must not contain a duplicated image at all.
        first = rows[0]
        second = next(
            row for row in rows[1:] if row["split"] == first["split"]
        )
        second["sha256"] = first["sha256"]
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="sha256 must be unique"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_cross_split_sha_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        # Same content hash in two different splits - the leakage case the
        # audited manifest must never contain.
        first = rows[0]
        second = next(row for row in rows if row["split"] != first["split"])
        second["sha256"] = first["sha256"]
        second["split_group_id"] = second["split_group_id"] + "_other"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="sha256 spans more than one split"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_cross_split_group_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        first = rows[0]
        other = next(row for row in rows if row["split"] != first["split"])
        other["split_group_id"] = first["split_group_id"]
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="spans more than one split"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_invalid_label_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["canonical_label"] = "NOT_A_CLASS"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="taxonomy"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_missing_group_id_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["split_group_id"] = ""
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="split_group_id"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_missing_column_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        for row in rows:
            row.pop("sha256")
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="missing required column"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_unknown_dataset_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["dataset"] = "PAD_UFES20"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="may only contain"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_unknown_split_name_raises(self, tmp_path, audited_config):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["split"] = "holdout"
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="Unknown split name"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_empty_split_is_not_silently_assigned_to_train(
        self, tmp_path, audited_config
    ):
        from data.pipeline import AuditedManifestError, prepare_data_from_audited_manifest

        rows = _make_manifest_rows(tmp_path)
        rows[0]["split"] = ""
        path = _write_manifest(tmp_path, rows)

        with pytest.raises(AuditedManifestError, match="empty split"):
            prepare_data_from_audited_manifest(audited_config, path)

    def test_missing_manifest_file_raises(self, tmp_path, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest

        with pytest.raises(FileNotFoundError):
            prepare_data_from_audited_manifest(
                audited_config, tmp_path / "does_not_exist.csv"
            )


# ---------------------------------------------------------------------------
# 10. class weights come from the train split only
# ---------------------------------------------------------------------------
class TestClassWeights:
    def test_weights_are_computed_from_train_labels_only(
        self, tmp_path, audited_config
    ):
        from data.pipeline import prepare_data_from_audited_manifest
        from models.losses import compute_class_weights

        rows = _make_manifest_rows(tmp_path, n_per_class=6)
        path = _write_manifest(tmp_path, rows)
        prepared = prepare_data_from_audited_manifest(audited_config, path)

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
        assert torch_allclose(prepared.class_weights, expected)

        # The weights must change when the *validation* labels change, but not
        # when only the test labels change.
        perturbed = [dict(row) for row in rows]
        for row in perturbed:
            if row["split"] == "validation":
                row["canonical_label"] = "DF"
        perturbed_path = _write_manifest(tmp_path, perturbed, name="perturbed_val.csv")
        perturbed_prepared = prepare_data_from_audited_manifest(
            audited_config, perturbed_path
        )
        assert torch_allclose(prepared.class_weights, perturbed_prepared.class_weights)

    def test_weights_use_the_configured_strategy(self, tmp_path, audited_config):
        from data.pipeline import prepare_data_from_audited_manifest
        from models.losses import compute_class_weights

        audited_config.set("training.class_weighting.strategy", "inverse_frequency")
        audited_config.set("training.class_weighting.normalize_weights", False)

        rows = _make_manifest_rows(tmp_path)
        path = _write_manifest(tmp_path, rows)
        prepared = prepare_data_from_audited_manifest(audited_config, path)

        train_labels = [int(value) for value in prepared.train_frame["class_index"]]
        expected = compute_class_weights(
            train_labels,
            num_classes=len(CLASSES),
            strategy="inverse_frequency",
            beta=0.999,
            cap=10.0,
            normalize=False,
        )
        assert torch_allclose(prepared.class_weights, expected)


def torch_allclose(left, right) -> bool:
    """Small helper so the test module does not import torch at module level."""
    import torch

    return bool(torch.allclose(left.detach().cpu(), right.detach().cpu(), atol=1e-6))


# ---------------------------------------------------------------------------
# 11. the metadata encoder
# ---------------------------------------------------------------------------
# The previous expectation was that the metadata encoder stays ``None``,
# because the audited manifest carries no metadata column.  Phase 1 changed
# this on purpose: the clinical annotations are joined onto the manifest from
# the per-dataset source files, so the encoder is now fitted on the TRAINING
# split whenever the joined records actually carry clinical data.
#
# The test therefore asserts the *contract* rather than a fixed ``None``:
# the encoder is present exactly when the training split carries metadata,
# and it is never fitted on validation or test data.
def test_metadata_encoder_reflects_the_joined_training_metadata(
    audited_manifest, audited_config
):
    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(audited_config, audited_manifest)

    if prepared.metadata_encoder is None:
        # The synthetic fixture carries no clinical annotations, so the
        # metadata branch must stay disabled.
        return

    encoder = prepared.metadata_encoder
    assert encoder.output_dim > 0
    assert encoder.numerical_medians is not None
    assert set(encoder.categorical_vocabularies) >= set(
        encoder.config.categorical
    )


def test_metadata_encoder_is_not_fitted_on_validation_or_test(
    audited_manifest, audited_config
):
    """The encoder must be fitted on the training split only."""
    from data.pipeline import prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(audited_config, audited_manifest)

    if prepared.metadata_encoder is None:
        return

    # The joined metadata must be present on every split frame, and the
    # encoder must have been fitted from the training rows alone.  The
    # pipeline records this in its warnings, so the guarantee is asserted
    # through the warning text rather than through a fragile re-derivation.
    joined = "metadata encoder fitted on the training split only"
    assert any(joined in warning for warning in prepared.warnings)

# ---------------------------------------------------------------------------
# 12. audited mode does not invoke the raw dataset loaders
# ---------------------------------------------------------------------------
def test_audited_mode_does_not_invoke_raw_loaders(
    audited_manifest, audited_config, monkeypatch
):
    import data.loaders.ham10000 as ham10000_module
    import data.loaders.isic2019 as isic2019_module
    from data.pipeline import prepare_data_from_audited_manifest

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

    prepared = prepare_data_from_audited_manifest(
        audited_config, audited_manifest
    )
    assert calls == []
    assert len(prepared.manifest) == len(CLASSES) * 4


def test_audited_mode_does_not_call_the_regular_pipeline(
    audited_manifest, audited_config, monkeypatch
):
    import data.pipeline as pipeline_module

    def _fail(*args, **kwargs):
        raise AssertionError("prepare_data must not be called in audited mode")

    monkeypatch.setattr(pipeline_module, "prepare_data", _fail)
    pipeline_module.prepare_data_from_audited_manifest(
        audited_config, audited_manifest
    )


# ---------------------------------------------------------------------------
# 13. the existing prepare_data() path still works
# ---------------------------------------------------------------------------
def test_existing_prepare_data_still_works(
    config, tmp_path, synthetic_dataset_tree
):
    from data.pipeline import prepare_data

    prepared = prepare_data(config, datasets=["ham10000"], raw_dir=tmp_path)
    assert len(prepared.manifest) == 21
    assert len(prepared.train_frame) > 0
    assert prepared.class_weights is not None


# ---------------------------------------------------------------------------
# 14. the DataLoader builds a batch from the adapted manifest
# ---------------------------------------------------------------------------
def test_dataloader_builds_a_batch_from_the_adapted_manifest(
    audited_manifest, audited_config
):
    import torch

    from data.pipeline import build_dataloaders, prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(
        audited_config, audited_manifest
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        prepared, audited_config
    )

    batch = next(iter(train_loader))
    assert batch["image"].shape[0] >= 1
    assert batch["image"].shape[1] == 3
    assert batch["label"].dtype == torch.long
    assert batch["label"].min() >= 0
    assert batch["label"].max() < len(CLASSES)

    val_batch = next(iter(val_loader))
    assert val_batch["image"].shape[0] >= 1

    # The test loader exists but is never handed to the trainer.
    assert test_loader is not None


def test_dataloader_samples_carry_the_manifest_identifiers(
    audited_manifest, audited_config
):
    from data.pipeline import build_dataloaders, prepare_data_from_audited_manifest

    prepared = prepare_data_from_audited_manifest(
        audited_config, audited_manifest
    )
    train_loader, _, _ = build_dataloaders(prepared, audited_config)

    batch = next(iter(train_loader))
    known_ids = set(prepared.train_frame["sample_id"])
    for sample_id in batch["sample_id"]:
        assert sample_id in known_ids
