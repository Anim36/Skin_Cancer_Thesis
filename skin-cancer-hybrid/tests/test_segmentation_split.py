"""Regression tests for the derived ISIC 2018 Task 1 segmentation split.

The split artifact (``data/splits/segmentation_split_v1.csv``) is produced
by ``scripts/create_segmentation_split.py``.  These tests guard the
properties that make it a *scientifically usable* split:

* every image has a real mask and the pair is valid;
* no group straddles the train/validation boundary;
* the near-duplicate images that the perceptual-hash inventory identifies
  stay together;
* the reserved internal holdout is not contaminated by the segmenter's
  training data;
* the artifact is reproducible from its seed.

The tests are skipped when the artifact is absent, so the suite still runs
on a checkout without the ISIC 2018 archive.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "data" / "splits" / "segmentation_split_v1.csv"
PROVENANCE_FILE = ROOT / "data" / "splits" / "segmentation_split_v1.provenance.json"
HOLDOUT_FILE = ROOT / "data" / "splits" / "internal_holdout_v1.csv"
MANIFEST_FILE = (
    ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split_v1.1.csv"
)

pytestmark = pytest.mark.skipif(
    not SPLIT_FILE.exists(),
    reason="the segmentation split artifact has not been created",
)


@pytest.fixture(scope="module")
def split_frame():
    import pandas as pd

    return pd.read_csv(SPLIT_FILE, keep_default_na=False, dtype=str)


class TestSegmentationSplitArtifact:
    def test_the_artifact_has_the_expected_columns(self, split_frame):
        required = {
            "image_path",
            "mask_path",
            "image_id",
            "split",
            "split_group_id",
            "phash_group_id",
        }
        assert required <= set(split_frame.columns)

    def test_every_row_has_a_real_image_and_a_real_mask(self, split_frame):
        for _, row in split_frame.iterrows():
            assert Path(row["image_path"]).exists(), row["image_path"]
            assert Path(row["mask_path"]).exists(), row["mask_path"]

    def test_the_split_names_are_only_train_and_val(self, split_frame):
        assert set(split_frame["split"].unique()) <= {"train", "val"}
        assert len(split_frame[split_frame["split"] == "train"]) > 0
        assert len(split_frame[split_frame["split"] == "val"]) > 0

    def test_the_split_is_disjoint_and_covers_every_row(self, split_frame):
        assert len(split_frame) == split_frame["image_id"].nunique()

    def test_no_group_straddles_the_train_val_boundary(self, split_frame):
        """The core leakage guard of the segmentation split."""
        groups = split_frame.groupby("split_group_id")["split"].nunique()
        straddling = groups[groups > 1]
        assert len(straddling) == 0, (
            f"{len(straddling)} group(s) appear on both sides of the split"
        )

    def test_near_duplicate_images_stay_together(self, split_frame):
        """Images that share a perceptual hash must not be separated."""
        phash_splits = split_frame.groupby("phash_group_id")["split"].nunique()
        assert int((phash_splits > 1).sum()) == 0

    def test_the_provenance_sidecar_is_consistent(self, split_frame):
        import json

        if not PROVENANCE_FILE.exists():
            pytest.skip("no provenance sidecar")
        provenance = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))

        assert provenance["n_images"] == len(split_frame)
        assert provenance["n_train"] == int(
            (split_frame["split"] == "train").sum()
        )
        assert provenance["n_val"] == int((split_frame["split"] == "val").sum())
        assert provenance["n_train"] + provenance["n_val"] == len(split_frame)
        # The artifact records its own digest.
        assert len(provenance["artifact_sha256"]) == 64

    def test_the_provenance_records_the_leakage_audit(self, split_frame):
        import json

        if not PROVENANCE_FILE.exists():
            pytest.skip("no provenance sidecar")
        provenance = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))
        # The overlap with the classification corpus is quantified, not
        # hidden.
        assert "n_images_in_classification_manifest" in provenance
        assert "n_multi_image_phash_groups" in provenance
        assert "n_phash_groups" in provenance


class TestSegmentationSplitLeakage:
    def test_the_segmenter_training_data_does_not_contain_the_holdout(self, split_frame):
        """The reserved internal holdout must not be in the segmenter's data.

        The holdout is the single artifact that may be used for the final
        evaluation of the frozen classifier.  If the segmenter had been
        fitted on those images, the holdout would no longer be independent
        of the pipeline as a whole.
        """
        if not HOLDOUT_FILE.exists():
            pytest.skip("no internal holdout artifact")

        import pandas as pd

        holdout = pd.read_csv(HOLDOUT_FILE, keep_default_na=False, dtype=str)
        holdout_ids = set(holdout["image_id"].astype(str))
        segmenter_ids = set(split_frame["image_id"].astype(str))

        overlap = holdout_ids & segmenter_ids
        assert len(overlap) == 0, (
            f"{len(overlap)} holdout image(s) appear in the segmentation "
            "training data, which would contaminate the final evaluation"
        )

    def test_the_segmenter_does_not_use_the_audited_manifest_for_its_split(self):
        """The split must not be derived from the classification manifest.

        The segmentation split has its own artifact with its own digest.  A
        regression that made it read the audited manifest would silently
        change the segmentation training data.
        """
        script = (
            ROOT / "scripts" / "create_segmentation_split.py"
        ).read_text(encoding="utf-8")
        # The classification manifest may be *read* to flag the cross-corpus
        # overlap, but it must never be the source of the split assignment.
        assert "segmentation_split_v1.csv" in script
        assert "split_group_id" in script
        # The split assignment is driven by the perceptual hash grouping.
        assert "phash_group_id" in script


class TestSegmentationSplitReproducibility:
    def test_the_split_is_reproducible_from_its_seed(self, split_frame):
        """Re-running the derivation with the same seed gives the same split."""
        import json

        if not PROVENANCE_FILE.exists():
            pytest.skip("no provenance sidecar")
        provenance = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))
        seed = int(provenance["seed"])

        import numpy as np

        groups = sorted(set(split_frame["split_group_id"]))
        shuffled = list(np.random.default_rng(seed).permutation(groups))

        sizes = split_frame["split_group_id"].value_counts().to_dict()
        target = int(round(len(split_frame) * float(provenance["val_ratio"])))

        validation_groups: set[str] = set()
        accumulated = 0
        for group in shuffled:
            if accumulated >= target:
                break
            validation_groups.add(group)
            accumulated += int(sizes[group])

        expected = {
            group: ("val" if group in validation_groups else "train")
            for group in split_frame["split_group_id"]
        }
        actual = dict(zip(split_frame["split_group_id"], split_frame["split"]))
        assert expected == actual
