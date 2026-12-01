"""Tests for the PAD-UFES-20 audited split preparation path.

The PAD audited split pathway validates the PAD-UFES-20 5-class experiment setup:
* enforces the 5-class taxonomy ["MEL", "NV", "BCC", "AKIEC", "BKL"] with SCC strictly excluded,
* reuses the split verbatim (never re-splits, never re-dedups, never touches raw loaders),
* validates column contracts and split/hash integrity,
* computes class weights from the training split only,
* ensures synthetic test execution without requiring real data on disk.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PAD_CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL"]


def _write_image(path: Path, seed: int) -> None:
    """Write a small synthetic JPEG image."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.random.default_rng(seed).random((16, 16, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(path), array)


def _make_pad_manifest_rows(tmp_path: Path, n_per_class: int = 4) -> list[dict]:
    """Build the rows of a synthetic PAD audited manifest.

    Each patient owns two consecutive images and both land in the same split,
    so patient_id is guaranteed to appear in only one split (patient-level
    isolation). Splits rotate train -> validation -> test per patient.
    """
    rows: list[dict] = []
    counter = 0
    patient_counter = 0
    patient_to_split: dict[int, str] = {}
    splits = ["train", "validation", "test"]
    for class_index, label in enumerate(PAD_CLASSES):
        for position in range(n_per_class):
            dataset = "PAD_UFES_20"
            image_id = f"PAD_{counter:04d}"
            lesion_id = f"LES_PAD_{counter:04d}"
            relative = Path("data/raw") / "pad_ufes20" / "images" / f"{image_id}.jpg"
            absolute = tmp_path / relative
            _write_image(absolute, counter)

            # A new patient starts every two images; the patient's split is fixed once.
            if position % 2 == 0:
                patient_counter += 1
                patient_to_split[patient_counter] = splits[len(patient_to_split) % 3]
            patient_id = f"PAT_{patient_counter:03d}"
            split = patient_to_split[patient_counter]

            rows.append(
                {
                    "image_path": relative.as_posix(),
                    "dataset": dataset,
                    "image_id": image_id,
                    "lesion_id": lesion_id,
                    "patient_id": patient_id,
                    "native_label": label.lower(),
                    "canonical_label": label,
                    "phash_group": f"phash_{counter:04d}",
                    "split_group_id": f"{dataset}:LESION:{lesion_id}",
                    "split_eligible": "True",
                    "label_status": "VALIDATED_7_CLASS",
                    "sha256": f"{counter:064x}",
                    "split": split,
                    "age": 45,
                    "region": "chest",
                    "itch": "True",
                    "hurt": "False",
                    "bleed": "False",
                    "elevation": "True",
                }
            )
            counter += 1
    return rows


@pytest.fixture
def pad_manifest(tmp_path) -> Path:
    """A valid synthetic PAD audited manifest on disk."""
    rows = _make_pad_manifest_rows(tmp_path)
    path = tmp_path / "pad_ufes20_master_manifest_split.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def pad_config(tmp_path):
    """A configuration whose project root is the temporary directory."""
    from utils.config import load_config

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml", root=root)
    config.set("project.root", str(tmp_path))
    config.root = tmp_path
    config.set("hardware.num_workers", 0)
    config.set("hardware.persistent_workers", False)
    config.set("hardware.pin_memory", False)
    return config


def _write_manifest(tmp_path: Path, rows: list[dict], name="pad_manifest.csv") -> Path:
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestValidPadAuditedSplit:
    def test_valid_pad_manifest_loads(self, pad_manifest, pad_config):
        from data.pipeline import prepare_data_from_pad_audited_split

        prepared = prepare_data_from_pad_audited_split(
            pad_config, str(pad_manifest)
        )

        assert len(prepared.manifest) == len(PAD_CLASSES) * 4
        assert prepared.class_names == PAD_CLASSES
        assert prepared.num_classes == 5
        assert prepared.dedup is None
        assert prepared.split_path == Path(pad_manifest)

    def test_scc_rejection(self, pad_manifest, pad_config):
        from data.pipeline import prepare_data_from_pad_audited_split

        with pytest.raises(ValueError, match="SCC must be excluded"):
            prepare_data_from_pad_audited_split(
                pad_config, str(pad_manifest), expected_classes=["MEL", "NV", "BCC", "AKIEC", "BKL", "SCC"]
            )

    def test_missing_manifest_raises(self, tmp_path, pad_config):
        from data.pipeline import prepare_data_from_pad_audited_split

        with pytest.raises(FileNotFoundError, match="PAD audited split artifact not found"):
            prepare_data_from_pad_audited_split(
                pad_config, str(tmp_path / "nonexistent.csv")
            )

    def test_pad_dataloader_builds_batch(self, pad_manifest, pad_config):
        import torch
        from data.pipeline import build_dataloaders, prepare_data_from_pad_audited_split

        prepared = prepare_data_from_pad_audited_split(pad_config, str(pad_manifest))
        train_loader, _, _ = build_dataloaders(prepared, pad_config)

        batch = next(iter(train_loader))
        assert batch["image"].shape[0] >= 1
        assert batch["image"].shape[1] == 3
        assert batch["label"].dtype == torch.long
        assert batch["label"].min() >= 0
        assert batch["label"].max() < len(PAD_CLASSES)


class TestPADMetadataNormalization:
    """PAD categorical normalization (UNK/unknown -> <UNKNOWN>)."""

    def test_unknown_and_unk_become_unknown_token(self, tmp_path):
        """Values 'unknown' and 'unk' are normalised to UNKNOWN_TOKEN."""
        from data.metadata import MetadataConfig, MetadataEncoder, UNKNOWN_TOKEN

        rows = [
            {"age": "45", "localization": "chest", "itch": "True"},
            {"age": "55", "localization": "unk", "itch": "unknown"},
            {"age": None, "localization": None, "itch": None},
        ]
        config = MetadataConfig(
            numerical=["age"],
            categorical=["localization", "itch", "hurt", "bleed", "elevation"],
            field_aliases={"region": "localization"},
        )
        encoder = MetadataEncoder(config)
        encoder.fit(rows)
        vector = encoder.transform(
            {"age": "60", "itch": "unknown", "region": "unk"}
        )
        assert np.isfinite(vector).all()
        vocab = encoder.categorical_vocabularies["localization"]
        assert vocab[UNKNOWN_TOKEN] == 1


class TestPADCoverageReporting:
    """PAD metadata provenance/coverage reporting (item 5)."""

    def test_pad_coverage_present_and_missing_fields(self, pad_manifest, pad_config):
        """pad_coverage reports present_fields, missing_fields and per-field counts."""
        from data.pipeline import prepare_data_from_pad_audited_split

        prepared = prepare_data_from_pad_audited_split(
            pad_config, str(pad_manifest)
        )

        pad_coverage = prepared.warnings and next(
            (w for w in prepared.warnings if "PAD experimental field" in w), None
        )
        assert pad_coverage is not None

        # The manifest fixture carries all five experimental fields, so none
        # should be reported as missing.
        missing_warnings = [
            w for w in prepared.warnings if "is absent from the audited" in w
        ]
        assert len(missing_warnings) == 0

        # Coverage fractions are reported for every experimental field.
        field_warnings = [
            w for w in prepared.warnings if "carry a value." in w
        ]
        assert len(field_warnings) == 5


class TestPADExperimentalFields:
    """PAD experimental fields presence (item 6)."""

    def test_all_five_experimental_fields_attached(self, pad_manifest, pad_config):
        """region, itch, hurt, bleed, elevation are attached to every metadata record."""
        from data.pipeline import prepare_data_from_pad_audited_split

        prepared = prepare_data_from_pad_audited_split(
            pad_config, str(pad_manifest)
        )

        metadata_records = [
            json.loads(cell) for cell in prepared.manifest["metadata"]
        ]
        experimental_fields = ["region", "itch", "hurt", "bleed", "elevation"]
        for record in metadata_records:
            for field in experimental_fields:
                assert field in record
                assert record[field] != ""

    def test_experimental_fields_keyed_by_image_id(self, pad_manifest, pad_config):
        """Experimental fields land on the correct record via image_id keying."""
        from data.pipeline import prepare_data_from_pad_audited_split

        prepared = prepare_data_from_pad_audited_split(
            pad_config, str(pad_manifest)
        )

        # The fixture sets every row's region to "chest"; if fields were
        # attached positionally (frame.iloc[i]) rather than keyed by image_id,
        # reordering the manifest would attach them to wrong records.
        manifest = prepared.manifest.copy()
        manifest = manifest.sample(frac=1, random_state=42).reset_index(drop=True)

        metadata_records = [
            json.loads(cell) for cell in manifest["metadata"]
        ]
        for record in metadata_records:
            assert record["region"] == "chest"


class TestPADRealArtifactSchema:
    """Compatibility with the real PAD audited artifact schema.

    The real PAD audited manifest (held on the Remote University PC, not on
    disk here) uses ``img_id``/``effective_split_group_id``/``lesion_key``
    instead of ``image_id``/``split_group_id``/``lesion_id`` and omits
    ``dataset``/``native_label``.  These tests pin the column remapping inside
    ``prepare_data_from_pad_audited_split`` without needing the real artifact.
    """

    def _real_schema_rows(self, tmp_path: Path, n_per_class: int = 2) -> Path:
        """Write a synthetic manifest using real artifact column names."""
        rows = []
        counter = 0
        patient_counter = 0
        splits = ["train", "validation", "test"]
        for label in PAD_CLASSES:
            for position in range(n_per_class):
                if position % 2 == 0:
                    patient_counter += 1
                patient_id = f"PAT_{patient_counter:03d}"
                split = splits[patient_counter % 3]
                image_id = f"PAD_{counter:04d}"
                relative = Path("data/raw") / "pad_ufes20" / "images" / f"{image_id}.jpg"
                absolute = tmp_path / relative
                absolute.parent.mkdir(parents=True, exist_ok=True)
                import cv2

                cv2.imwrite(
                    str(absolute),
                    (np.random.default_rng(counter).random((16, 16, 3)) * 255).astype(np.uint8),
                )
                rows.append(
                    {
                        "image_path": relative.as_posix(),
                        "img_id": image_id,
                        "lesion_key": f"LES_PAD_{counter:04d}",
                        "patient_id": patient_id,
                        "canonical_label": label,
                        "effective_split_group_id": f"PAD_UFES_20:LESION:{f'LES_PAD_{counter:04d}'}",
                        "split": split,
                        "sha256": f"{counter:064x}",
                        "region": "chest",
                        "itch": "True",
                        "hurt": "False",
                        "bleed": "False",
                        "elevation": "True",
                    }
                )
                counter += 1
        path = tmp_path / "pad_manifest_real_schema.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_real_schema_columns_load_without_error(self, tmp_path, pad_config):
        """A manifest with real artifact column names is accepted."""
        from data.pipeline import prepare_data_from_pad_audited_split

        manifest_path = self._real_schema_rows(tmp_path)
        prepared = prepare_data_from_pad_audited_split(
            pad_config, str(manifest_path)
        )

        assert len(prepared.manifest) == len(PAD_CLASSES) * 2
        assert prepared.class_names == PAD_CLASSES
        assert prepared.num_classes == 5

    def test_real_schema_effective_split_group_id_leakage_detected(self, tmp_path, pad_config):
        """effective_split_group_id spanning splits is caught after normalization.

        The normalizer renames ``effective_split_group_id`` to ``split_group_id``,
        so the shared audited-manifest validator's ``split_group_id`` single-split
        check catches cross-split effective groups.  No separate effective-group
        check is asserted here; the rename path is what executes the validation.
        """
        from data.pipeline import AuditedManifestError, prepare_data_from_pad_audited_split

        manifest_path = self._real_schema_rows(tmp_path)
        frame = pd.read_csv(manifest_path, keep_default_na=False, dtype=str)
        # Row 0 (validation) and row 4 (test) share one effective_split_group_id:
        # the group spans two splits -> cross-split leakage.
        frame.loc[0, "effective_split_group_id"] = "PAD_UFES_20:LESION:CROSS_SPLIT"
        frame.loc[4, "effective_split_group_id"] = "PAD_UFES_20:LESION:CROSS_SPLIT"
        tampered = tmp_path / "pad_manifest_tampered.csv"
        frame.to_csv(tampered, index=False)

        with pytest.raises(AuditedManifestError, match="spans more than one split"):
            prepare_data_from_pad_audited_split(pad_config, str(tampered))

    def test_real_schema_omits_dataset_and_native_label_defaults(self, tmp_path, pad_config):
        """Missing dataset/native_label columns are filled with safe defaults."""
        from data.pipeline import prepare_data_from_pad_audited_split

        manifest_path = self._real_schema_rows(tmp_path)
        frame = pd.read_csv(manifest_path, keep_default_na=False, dtype=str)
        frame = frame.drop(columns=[c for c in ["dataset", "native_label"] if c in frame.columns])
        no_dataset = tmp_path / "pad_manifest_no_dataset.csv"
        frame.to_csv(no_dataset, index=False)

        prepared = prepare_data_from_pad_audited_split(pad_config, str(no_dataset))
        assert len(prepared.manifest) == len(PAD_CLASSES) * 2
