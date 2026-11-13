"""Regression tests for the metadata data-integrity fixes (Phase E).

These tests lock in the behaviour that was established by the Phase E
metadata audit:

* **Case-insensitive dataset joining** - the manifest spells a dataset in
  upper case (``HAM10000``, ``ISIC2019``) while the loader registry and the
  configuration use lower case.  A case-sensitive comparison made the join
  match *zero* rows, which looked like a missing metadata file.  The join
  must now match regardless of the case.
* **The original manifest values are preserved** - normalisation applies to
  the *identifier* only; the manifest's own ``dataset`` column is never
  rewritten.
* **Unknown dataset names are reported, never guessed** - an unrecognised
  spelling must not be silently mapped onto another dataset.
* **Duplicate join keys are detected** - a duplicated image id would make
  the join ambiguous, because the annotation table is keyed by the id.
* **Nothing is silently discarded** - every unmatched row is counted and
  reported.

The tests use synthetic tables in a temporary directory, so they never read
the real annotation files and never depend on the audited manifest.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from data.dataset_names import (
    CANONICAL_DATASETS,
    build_dataset_name_index,
    canonical_dataset_key,
    is_known_dataset,
    normalise_dataset_name,
)
from data.metadata_join import (
    MetadataSourceSpec,
    duplicate_metadata_keys,
    join_metadata,
    metadata_presence,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _write_annotation_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "lesion_id",
                "image_id",
                "dx",
                "age",
                "sex",
                "localization",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _spec(dataset: str, relative_path: str) -> MetadataSourceSpec:
    return MetadataSourceSpec(
        dataset=dataset,
        metadata_path=relative_path,
        id_column="image_id",
        age_column="age",
        sex_column="sex",
        location_column="localization",
        location_field="location_ham",
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A temporary project root holding one small annotation table."""
    _write_annotation_csv(
        tmp_path / "ham" / "HAM10000_metadata",
        [
            {
                "lesion_id": "L1",
                "image_id": "ISIC_A",
                "dx": "bkl",
                "age": "40.0",
                "sex": "male",
                "localization": "face",
            },
            {
                "lesion_id": "L2",
                "image_id": "ISIC_B",
                "dx": "nv",
                "age": "55.0",
                "sex": "female",
                "localization": "trunk",
            },
        ],
    )
    return tmp_path


def _manifest(rows: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ===========================================================================
# data/dataset_names.py - the canonical identifier
# ===========================================================================
class TestCanonicalDatasetKey:
    def test_upper_and_lower_case_resolve_to_the_same_key(self):
        assert canonical_dataset_key("HAM10000") == canonical_dataset_key("ham10000")
        assert canonical_dataset_key("ISIC2019") == canonical_dataset_key("isic2019")

    def test_separators_are_ignored(self):
        assert canonical_dataset_key("ISIC 2019") == "isic2019"
        assert canonical_dataset_key("isic_2019") == "isic2019"
        assert canonical_dataset_key("ISIC-2019") == "isic2019"

    def test_surrounding_whitespace_is_ignored(self):
        assert canonical_dataset_key("  HAM10000  ") == "ham10000"

    def test_an_unknown_name_produces_an_unknown_key(self):
        assert canonical_dataset_key("ISIC_2019_2024") == "isic20192024"


class TestNormaliseDatasetName:
    def test_known_datasets_resolve(self):
        assert normalise_dataset_name("HAM10000") == "ham10000"
        assert normalise_dataset_name("ham10000") == "ham10000"
        assert normalise_dataset_name("ISIC2019") == "isic2019"

    def test_an_unknown_dataset_resolves_to_none(self):
        assert normalise_dataset_name("NOT_A_DATASET") is None

    def test_known_dataset_returns_none_rather_than_a_guess(self):
        # A name that merely *contains* a known dataset must not resolve.
        assert normalise_dataset_name("HAM10000_v2_extra") is None

    def test_is_known_dataset(self):
        assert is_known_dataset("HAM10000")
        assert is_known_dataset("isic2019")
        assert not is_known_dataset("isic2018_v2")

    def test_every_canonical_dataset_has_a_loader(self):
        from data.loaders import LOADERS

        assert set(CANONICAL_DATASETS) == set(LOADERS)


class TestBuildDatasetNameIndex:
    def test_known_spellings_are_mapped_to_the_canonical_name(self):
        resolution = build_dataset_name_index(["HAM10000", "isic2019"])
        assert resolution.canonical["HAM10000"] == "ham10000"
        assert resolution.canonical["isic2019"] == "isic2019"
        assert not resolution.has_unknown

    def test_unknown_spellings_are_reported_and_not_mapped(self):
        resolution = build_dataset_name_index(["HAM10000", "MYSTERY_2019"])
        assert resolution.unknown == ("MYSTERY_2019",)
        assert "MYSTERY_2019" not in resolution.canonical

    def test_a_known_spelling_is_never_overridden_by_an_alias(self):
        resolution = build_dataset_name_index(
            ["HAM10000"], extra_aliases={"HAM10000": "isic2019"}
        )
        assert resolution.canonical["HAM10000"] == "ham10000"

    def test_an_alias_pointing_at_an_unknown_dataset_is_rejected(self):
        with pytest.raises(ValueError, match="not a known dataset"):
            build_dataset_name_index([], extra_aliases={"X": "NOT_A_DATASET"})


# ===========================================================================
# data/metadata_join.py - the case-insensitive join
# ===========================================================================
class TestCaseInsensitiveJoin:
    def test_the_upper_case_manifest_matches_the_upper_case_spec(self, workspace):
        frame = _manifest(
            [
                {"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"},
                {"dataset": "HAM10000", "image_id": "ISIC_B", "split": "train"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        coverage = result.coverage
        assert coverage["matched_to_a_source_row"] == 2
        assert coverage["no_source_row"] == 0

    def test_the_lower_case_manifest_matches_the_upper_case_spec(self, workspace):
        """The Phase D failure mode: a case-sensitive join matched zero."""
        frame = _manifest(
            [
                {"dataset": "ham10000", "image_id": "ISIC_A", "split": "train"},
                {"dataset": "ham10000", "image_id": "ISIC_B", "split": "train"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        coverage = result.coverage
        assert coverage["matched_to_a_source_row"] == 2
        assert coverage["no_source_row"] == 0

    def test_the_upper_case_manifest_matches_the_lower_case_spec(self, workspace):
        frame = _manifest(
            [
                {"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("ham10000", "ham/HAM10000_metadata")])
        assert result.coverage["matched_to_a_source_row"] == 1

    def test_the_case_of_both_sides_does_not_change_the_clinical_values(
        self, workspace
    ):
        upper_frame = _manifest(
            [{"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"}]
        )
        lower_frame = _manifest(
            [{"dataset": "ham10000", "image_id": "ISIC_A", "split": "train"}]
        )
        spec = [_spec("HAM10000", "ham/HAM10000_metadata")]

        upper = join_metadata(upper_frame, workspace, specs=spec)
        lower = join_metadata(lower_frame, workspace, specs=spec)

        clinical = ("age", "sex", "location_ham", "location_isic",
                    "location_normalized")
        for field in clinical:
            assert upper.records[0][field] == lower.records[0][field]

    def test_the_original_manifest_dataset_values_are_preserved(self, workspace):
        frame = _manifest(
            [{"dataset": "ham10000", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert result.frame["dataset"].astype(str).tolist() == ["ham10000"]

    def test_the_provenance_records_the_manifest_spelling(self, workspace):
        frame = _manifest(
            [{"dataset": "ham10000", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert result.records[0]["metadata_source"] == "ham10000"

    def test_the_row_count_the_order_and_the_split_are_preserved(self, workspace):
        frame = _manifest(
            [
                {"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"},
                {"dataset": "HAM10000", "image_id": "ISIC_B", "split": "validation"},
                {"dataset": "HAM10000", "image_id": "NOPE", "split": "test"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert len(result.frame) == len(frame)
        assert result.frame["image_id"].astype(str).tolist() == [
            "ISIC_A",
            "ISIC_B",
            "NOPE",
        ]
        assert result.frame["split"].astype(str).tolist() == [
            "train",
            "validation",
            "test",
        ]

    def test_two_specs_for_the_same_dataset_are_rejected(self, workspace):
        frame = _manifest(
            [{"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"}]
        )
        with pytest.raises(ValueError, match="ambiguous"):
            join_metadata(
                frame,
                workspace,
                specs=[
                    _spec("HAM10000", "ham/HAM10000_metadata"),
                    _spec("ham10000", "ham/HAM10000_metadata"),
                ],
            )


class TestUnknownDatasetReporting:
    def test_an_unknown_dataset_is_reported_and_never_guessed(self, workspace):
        frame = _manifest(
            [{"dataset": "MYSTERY_2019", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        coverage = result.coverage

        assert coverage["dataset_names"]["unknown_datasets"] == ["MYSTERY_2019"]
        assert coverage["matched_to_a_source_row"] == 0
        assert coverage["no_source_row"] == 1
        # The row is counted, not discarded.
        assert coverage["dataset_names"]["unmatched_by_dataset"] == {
            "MYSTERY_2019": 1
        }
        assert len(result.records) == 1

    def test_an_unknown_dataset_produces_a_warning(self, workspace):
        frame = _manifest(
            [{"dataset": "MYSTERY_2019", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert any(
            "unknown dataset name" in warning for warning in result.warnings
        )

    def test_an_unknown_dataset_does_not_borrow_another_dataset_rows(self, workspace):
        """A wrong dataset name must not pick up a real row's metadata."""
        frame = _manifest(
            [{"dataset": "MYSTERY_2019", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert result.records[0]["age"] == "<MISSING>"
        assert result.records[0]["metadata_source"] == "<NONE>"


class TestUnmatchedRowsAreReported:
    def test_an_unmatched_id_is_counted_and_not_discarded(self, workspace):
        frame = _manifest(
            [
                {"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"},
                {"dataset": "HAM10000", "image_id": "MISSING", "split": "train"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        coverage = result.coverage

        assert coverage["total_rows"] == 2
        assert coverage["matched_to_a_source_row"] == 1
        assert coverage["no_source_row"] == 1
        assert len(result.records) == 2
        assert any(
            "no matching clinical annotation row" in warning
            for warning in result.warnings
        )

    def test_a_missing_annotation_file_degrades_the_coverage(self, tmp_path):
        frame = _manifest(
            [{"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(
            frame, tmp_path, specs=[_spec("HAM10000", "ham/does_not_exist.csv")]
        )
        assert result.coverage["matched_to_a_source_row"] == 0
        assert result.coverage["no_source_row"] == 1

    def test_the_presence_flag_marks_the_unmatched_row_as_absent(self, workspace):
        frame = _manifest(
            [
                {"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"},
                {"dataset": "HAM10000", "image_id": "MISSING", "split": "train"},
            ]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert metadata_presence(result.records) == [True, False]


class TestDuplicateJoinKeys:
    def test_a_duplicate_id_is_detected(self, workspace):
        _write_annotation_csv(
            workspace / "ham" / "HAM10000_metadata",
            [
                {
                    "lesion_id": "L1",
                    "image_id": "ISIC_A",
                    "dx": "bkl",
                    "age": "40.0",
                    "sex": "male",
                    "localization": "face",
                },
                {
                    "lesion_id": "L1",
                    "image_id": "ISIC_A",
                    "dx": "bkl",
                    "age": "41.0",
                    "sex": "male",
                    "localization": "face",
                },
            ],
        )
        spec = _spec("HAM10000", "ham/HAM10000_metadata")
        duplicates = duplicate_metadata_keys(spec, workspace)
        assert duplicates == {"ISIC_A": 2}

    def test_the_duplicate_is_reported_in_the_coverage(self, workspace):
        _write_annotation_csv(
            workspace / "ham" / "HAM10000_metadata",
            [
                {
                    "lesion_id": "L1",
                    "image_id": "ISIC_A",
                    "dx": "bkl",
                    "age": "40.0",
                    "sex": "male",
                    "localization": "face",
                },
                {
                    "lesion_id": "L1",
                    "image_id": "ISIC_A",
                    "dx": "bkl",
                    "age": "41.0",
                    "sex": "male",
                    "localization": "face",
                },
            ],
        )
        frame = _manifest(
            [{"dataset": "HAM10000", "image_id": "ISIC_A", "split": "train"}]
        )
        result = join_metadata(frame, workspace, specs=[_spec("HAM10000", "ham/HAM10000_metadata")])
        assert "HAM10000" in result.coverage["duplicate_join_keys"]
        assert any(
            "duplicated image id" in warning for warning in result.warnings
        )

    def test_a_unique_key_reports_no_duplicates(self, workspace):
        spec = _spec("HAM10000", "ham/HAM10000_metadata")
        assert duplicate_metadata_keys(spec, workspace) == {}

    def test_a_missing_file_reports_no_duplicates(self, tmp_path):
        spec = _spec("HAM10000", "ham/does_not_exist.csv")
        assert duplicate_metadata_keys(spec, tmp_path) == {}
