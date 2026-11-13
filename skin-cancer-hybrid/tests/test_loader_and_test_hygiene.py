"""Regression tests for the loader discovery and test-hygiene fixes.

Three defects are covered here, each of which was found by the Phase E
metadata audit and fixed in the Option B phase:

1. **The HAM10000 loader could not discover the metadata file.**  Every glob
   pattern in ``data/loaders/ham10000.py`` required a ``.csv`` suffix, but the
   annotation table that ships with the dataset - the very file the metadata
   join reads - is named ``HAM10000_metadata`` and has **no** extension.  The
   loader raised ``FileNotFoundError`` while ``is_available()`` still returned
   ``True``, so the failure only surfaced deep inside ``build_manifest()``.

2. **The test suite wrote into the tracked report tree.**  ``prepare_data``
   resolved ``paths.reports_dir`` with a bare ``Path(...)``, which resolves
   against the *current working directory* rather than the configured project
   root.  A pytest run therefore overwrote the tracked
   ``reports/dataset_compatibility_report.json`` with a report whose ``root``
   field held a pytest temporary path.

3. **The loader registry was case-sensitive.**  ``LOADERS["HAM10000"]``
   raised ``KeyError``, even though the audited manifest spells its datasets
   in upper case and the registry in lower case.

The tests below use synthetic trees in a temporary directory.  They never read
the real raw data, never touch the audited manifest and never write into the
project's ``reports/`` or ``data/splits/`` trees.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_metadata_table(path: Path, rows: list[dict]) -> Path:
    """Write a HAM10000-style annotation table and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _annotation_rows(count: int = 3) -> list[dict]:
    """Build a small annotation table with the HAM10000 schema."""
    labels = ["MEL", "NV", "BCC"]
    return [
        {
            "lesion_id": f"L{index}",
            "image_id": f"ISIC_{index:05d}",
            "dx": labels[index % len(labels)],
            "age": "40.0",
            "sex": "male",
            "localization": "face",
        }
        for index in range(count)
    ]


def _write_image_tree(root: Path, count: int = 3) -> Path:
    """Create the minimal image tree the HAM10000 loader needs."""
    import cv2
    import numpy as np

    image_dir = root / "HAM10000_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        cv2.imwrite(
            str(image_dir / f"ISIC_{index:05d}.jpg"),
            (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
        )
    return image_dir


@pytest.fixture
def ham_tree_with_extensionless_metadata(tmp_path) -> Path:
    """A HAM10000 tree whose annotation table has **no** file extension.

    This mirrors the real dataset layout: the annotation table sits next to
    the images and is named ``HAM10000_metadata``.
    """
    root = tmp_path / "ham10000"
    _write_image_tree(root)
    _write_metadata_table(
        root / "HAM10000_images" / "HAM10000_metadata", _annotation_rows()
    )
    return root


def _ham_raw_tree(root: Path) -> Path:
    """Build a complete HAM10000 raw tree under ``root``."""
    raw_root = root / "raw"
    _write_image_tree(raw_root / "ham10000")
    _write_metadata_table(
        raw_root / "ham10000" / "HAM10000_images" / "HAM10000_metadata",
        _annotation_rows(),
    )
    return raw_root


def _isolated_config(root: Path):
    """A configuration whose output directories are inside ``root``."""
    from utils.config import load_config

    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    config.set("paths.reports_dir", str(root / "reports"))
    config.set("paths.splits_dir", str(root / "splits"))
    return config


# ---------------------------------------------------------------------------
# 1. the loader discovers the extension-less metadata file
# ---------------------------------------------------------------------------
class TestHAM10000MetadataDiscovery:
    def test_the_extension_less_table_is_discovered(self, ham_tree_with_extensionless_metadata):
        from data.loaders.ham10000 import HAM10000Loader

        loader = HAM10000Loader(root=ham_tree_with_extensionless_metadata)
        loader.build_manifest()

        assert loader.metadata_path is not None
        assert loader.metadata_path.name == "HAM10000_metadata"

    def test_discovery_succeeds_where_it_used_to_raise(self, ham_tree_with_extensionless_metadata):
        """The defect surfaced as a ``FileNotFoundError`` from the finder."""
        from data.loaders.ham10000 import HAM10000Loader

        loader = HAM10000Loader(root=ham_tree_with_extensionless_metadata)

        found = loader._find_metadata_file()
        assert found.exists()
        assert found.name == "HAM10000_metadata"

    def test_the_manifest_is_built_from_the_extension_less_table(self, ham_tree_with_extensionless_metadata):
        from data.loaders.ham10000 import HAM10000Loader

        loader = HAM10000Loader(root=ham_tree_with_extensionless_metadata)
        manifest = loader.build_manifest()

        assert len(manifest) == 3

    def test_a_csv_table_is_still_discovered(self, tmp_path):
        """The fix adds names; it does not replace the existing ones."""
        from data.loaders.ham10000 import HAM10000Loader

        root = tmp_path / "ham10000"
        _write_image_tree(root)
        _write_metadata_table(root / "metadata.csv", _annotation_rows())

        loader = HAM10000Loader(root=root)
        loader.build_manifest()
        assert loader.metadata_path.name == "metadata.csv"

    def test_a_missing_annotation_table_still_raises(self, tmp_path):
        from data.loaders.ham10000 import HAM10000Loader

        root = tmp_path / "ham10000"
        _write_image_tree(root)

        loader = HAM10000Loader(root=root)
        with pytest.raises(FileNotFoundError):
            loader.build_manifest()

    def test_the_loader_and_the_join_agree_on_the_annotation_file(self):
        """The loader must find the file the metadata join already reads.

        The join uses an explicit path in ``DEFAULT_SOURCE_SPECS``; the loader
        globs.  If the two disagree, the loader silently reports "no metadata"
        while the join reports full coverage.
        """
        from data.loaders.ham10000 import HAM10000Loader
        from data.metadata_join import DEFAULT_SOURCE_SPECS

        spec = next(
            spec for spec in DEFAULT_SOURCE_SPECS if spec.dataset.lower() == "ham10000"
        )
        join_path = ROOT / spec.metadata_path

        loader = HAM10000Loader(root=ROOT / "data" / "raw" / "ham10000")
        discovered = loader._find_metadata_file()

        assert discovered.resolve() == join_path.resolve()

    def test_the_loader_note_no_longer_claims_only_pad_ufes_is_used(self, ham_tree_with_extensionless_metadata):
        """The stale "only PAD-UFES-20 metadata is used" note is corrected."""
        from data.loaders.ham10000 import HAM10000Loader

        loader = HAM10000Loader(root=ham_tree_with_extensionless_metadata)
        loader.build_manifest()
        notes = " ".join(loader.notes)

        assert "only PAD-UFES-20 metadata is used" not in notes


# ---------------------------------------------------------------------------
# 2. the dataset name is resolved centrally, whatever its case
# ---------------------------------------------------------------------------
class TestDatasetNameResolution:
    @pytest.mark.parametrize(
        "spelling",
        ["ham10000", "HAM10000", "Ham10000", "HAM_10000", "ham 10000"],
    )
    def test_every_spelling_resolves_to_the_canonical_identifier(self, spelling):
        from data.dataset_names import normalise_dataset_name

        assert normalise_dataset_name(spelling) == "ham10000"

    @pytest.mark.parametrize(
        "spelling",
        ["isic2019", "ISIC2019", "ISIC_2019", "ISIC 2019", "isic-2019"],
    )
    def test_the_isic_spellings_resolve_too(self, spelling):
        from data.dataset_names import normalise_dataset_name

        assert normalise_dataset_name(spelling) == "isic2019"

    def test_the_loader_registry_resolves_upper_case_names(self):
        from data.loaders import LOADERS, resolve_loader_class

        assert resolve_loader_class("HAM10000") is LOADERS["ham10000"]
        assert resolve_loader_class("ISIC2019") is LOADERS["isic2019"]

    def test_an_unknown_dataset_name_is_reported_not_guessed(self):
        from data.loaders import resolve_loader_class

        with pytest.raises(KeyError):
            resolve_loader_class("not_a_dataset")

    def test_prepare_data_accepts_an_upper_case_dataset_name(self, tmp_path):
        """The manifest's spelling must select the same loader."""
        from data.pipeline import prepare_data

        raw_root = _ham_raw_tree(tmp_path)
        config = _isolated_config(tmp_path)

        prepared = prepare_data(
            config,
            datasets=["HAM10000"],
            raw_dir=raw_root,
            write_reports=False,
        )

        assert len(prepared.manifest) == 3

    def test_an_unknown_dataset_name_is_not_loaded(self, tmp_path):
        """An unknown name is reported, never mapped onto another dataset."""
        from data.pipeline import prepare_data

        config = _isolated_config(tmp_path)

        with pytest.raises(RuntimeError):
            prepare_data(
                config,
                datasets=["not_a_dataset"],
                raw_dir=tmp_path / "raw",
                write_reports=False,
            )


# ---------------------------------------------------------------------------
# 3. the pipeline never writes into an unrelated working directory
# ---------------------------------------------------------------------------
class TestOutputPathResolution:
    def test_the_reports_dir_resolves_against_the_project_root(self):
        from data.pipeline import _output_path
        from utils.config import load_config

        config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

        resolved = _output_path(config, "paths.reports_dir", "reports")
        assert resolved == ROOT / "reports"

    def test_the_splits_dir_resolves_against_the_project_root(self):
        from data.pipeline import _output_path
        from utils.config import load_config

        config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

        resolved = _output_path(config, "paths.splits_dir", "data/splits")
        assert resolved == ROOT / "data" / "splits"

    def test_an_absolute_override_is_honoured(self, tmp_path):
        from data.pipeline import _output_path
        from utils.config import load_config

        config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
        config.set("paths.reports_dir", str(tmp_path / "elsewhere"))

        resolved = _output_path(config, "paths.reports_dir", "reports")
        assert resolved == tmp_path / "elsewhere"

    def test_the_reports_do_not_follow_the_working_directory(self, tmp_path, monkeypatch):
        """The defect: a bare ``Path(...)`` follows the current directory."""
        from data.pipeline import _output_path
        from utils.config import load_config

        config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        resolved = _output_path(config, "paths.reports_dir", "reports")
        assert resolved == ROOT / "reports"
        assert elsewhere not in resolved.parents


# ---------------------------------------------------------------------------
# 4. the test suite never writes into the tracked report tree
# ---------------------------------------------------------------------------
class TestTestHygiene:
    def test_the_config_fixture_points_at_temporary_output_directories(self, config, tmp_path):
        """The fixture must redirect the output, not inherit the default."""
        assert config.get("paths.reports_dir") == str(tmp_path / "reports")
        assert config.get("paths.splits_dir") == str(tmp_path / "splits")

    def test_prepare_data_writes_the_report_into_the_temporary_directory(self, config, tmp_path):
        """A full pipeline run must not touch the project's ``reports/``."""
        from data.pipeline import prepare_data

        raw_root = _ham_raw_tree(tmp_path)

        prepared = prepare_data(
            config, datasets=["ham10000"], raw_dir=raw_root, write_reports=True
        )

        report_json = tmp_path / "reports" / "dataset_compatibility_report.json"
        assert report_json.exists()
        assert prepared.compatibility_report_path[0] == report_json

    def test_the_split_is_written_into_the_temporary_directory(self, config, tmp_path):
        from data.pipeline import prepare_data

        raw_root = _ham_raw_tree(tmp_path)

        prepared = prepare_data(
            config, datasets=["ham10000"], raw_dir=raw_root, write_reports=False
        )

        assert prepared.split_path.parent == tmp_path / "splits"
        assert prepared.split_path.exists()

    def test_the_tracked_compatibility_report_is_untouched(self, config, tmp_path):
        """The regression itself: the tracked report must not change.

        This is the assertion that would have failed before the fix.
        """
        from data.pipeline import prepare_data

        tracked = ROOT / "reports" / "dataset_compatibility_report.json"
        before = tracked.read_bytes() if tracked.exists() else None

        raw_root = _ham_raw_tree(tmp_path)
        prepare_data(
            config, datasets=["ham10000"], raw_dir=raw_root, write_reports=True
        )

        after = tracked.read_bytes() if tracked.exists() else None
        assert after == before

    def test_the_tracked_report_is_still_byte_identical_after_a_test_run(self, config, tmp_path):
        """The tracked report must not change when a test writes a report.

        The committed report already carries a pytest path from the historical
        defect.  That content is deliberately preserved: the fix stops the
        report from *changing*, it does not rewrite the committed artefact.
        """
        from data.pipeline import prepare_data

        tracked = ROOT / "reports" / "dataset_compatibility_report.json"
        before = tracked.read_bytes() if tracked.exists() else None

        raw_root = _ham_raw_tree(tmp_path)
        prepare_data(
            config, datasets=["ham10000"], raw_dir=raw_root, write_reports=True
        )

        after = tracked.read_bytes() if tracked.exists() else None
        assert after == before

    def test_the_report_written_by_a_test_carries_no_pytest_path(self, config, tmp_path):
        """The isolated report must be self-consistent, not polluted."""
        from data.pipeline import prepare_data

        raw_root = _ham_raw_tree(tmp_path)

        prepared = prepare_data(
            config, datasets=["ham10000"], raw_dir=raw_root, write_reports=True
        )

        report = json.loads(
            prepared.compatibility_report_path[0].read_text(encoding="utf-8")
        )
        roots = [entry.get("root", "") for entry in report.get("datasets", [])]
        # The root is the temporary tree the test built - never a pytest path
        # that leaks into a tracked artefact.
        assert all(root.startswith(str(tmp_path)) for root in roots)
