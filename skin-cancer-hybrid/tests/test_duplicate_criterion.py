"""Regression tests for the near-duplicate criterion.

The criterion was replaced after the final pre-training audit found the
production one unreliable.  These tests pin the two behaviours that matter:

* the confirmed cross-split duplicate ``ISIC_0027027 | ISIC_0029036`` **is**
  detected - the old 256-bit difference hash missed it (distance 33 against
  a threshold of 4);
* visually different dermoscopy images that share a dermoscope field, a
  border and a background are **not** detected as duplicates.

The synthetic tests reproduce the structure of a dermoscopy frame (a bright
circular field on a dark background with a lesion inside it), so they run
without the research dataset.  The tests that use the real images skip
themselves when the dataset is not present.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from data.deduplication import (
    compute_blocking_descriptor,
    compute_perceptual_hash,
    hamming_distance,
)
from data.duplicate_detection import (
    DenseMatchConfig,
    dense_match_scores,
    evaluate_pair,
    flatten_image,
    load_flattened_gray,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split.csv"

#: The one genuine cross-split duplicate the audit found.
CONFIRMED_PAIR = ("ISIC_0027027", "ISIC_0029036")

#: Real pairs that are visually different but share a dermoscope field, a
#: border and a background.  They are the hardest negatives in the
#: human-labelled control set.
HARD_NEGATIVE_PAIRS = [
    ("ISIC_0059753", "ISIC_0071593"),
    ("ISIC_0066965", "ISIC_0070154"),
    ("ISIC_0060085", "ISIC_0069799"),
    ("ISIC_0063476", "ISIC_0069822"),
]

#: Real duplicate pairs from the audit's positive controls.
POSITIVE_CONTROL_PAIRS = [
    ("ISIC_0024333", "ISIC_0024630"),
    ("ISIC_0024908", "ISIC_0030079"),
    ("ISIC_0026455", "ISIC_0031839"),
    ("ISIC_0030444", "ISIC_0030973"),
    ("ISIC_0054673", "ISIC_0068975"),
    ("ISIC_0063803", "ISIC_0069249"),
    ("ISIC_0069494", "ISIC_0069569"),
]


# ---------------------------------------------------------------------------
# Synthetic dermoscopy-like frames
# ---------------------------------------------------------------------------
def _dermoscopy_frame(
    lesion_center: tuple[int, int],
    lesion_radius: int = 34,
    seed: int = 0,
    size: int = 600,
) -> np.ndarray:
    """Build a dermoscopy-like frame: bright circular field, dark surround.

    The circular field and the dark surround are the *shared* structure
    between two different patients' images; only the lesion differs.
    """
    import cv2

    rng = np.random.default_rng(seed)
    frame = np.full((size, size, 3), 18, dtype=np.uint8)

    center = size // 2
    radius = int(size * 0.42)
    cv2.circle(frame, (center, center), radius, (232, 216, 204), -1)

    # Skin texture inside the field.
    field = frame[
        center - radius : center + radius, center - radius : center + radius
    ]
    noise = rng.normal(0, 7, field.shape).astype(np.float32)
    field[:] = np.clip(field.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # The lesion.
    cv2.ellipse(
        frame,
        lesion_center,
        (lesion_radius, int(lesion_radius * 0.8)),
        25,
        0,
        360,
        (96, 74, 60),
        -1,
    )
    return frame


def _write_jpeg(path: Path, image: np.ndarray, quality: int = 95) -> Path:
    import cv2

    cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return path


# ---------------------------------------------------------------------------
# The criterion
# ---------------------------------------------------------------------------
class TestDenseMatchingCriterion:
    def test_a_re_encoded_duplicate_is_detected(self, tmp_path):
        """The same photograph, re-encoded, is a near-duplicate."""
        import cv2

        frame = _dermoscopy_frame((300, 320), seed=3)
        first = _write_jpeg(tmp_path / "a.jpg", frame, quality=95)
        second = _write_jpeg(tmp_path / "b.jpg", frame, quality=72)

        # The two files really are different on disk.
        assert first.read_bytes() != second.read_bytes()

        result = evaluate_pair(first, second)
        assert result["evaluated"] is True
        assert result["is_duplicate"] is True
        assert result["location_consistency"] >= DenseMatchConfig().duplicate_consistency

    def test_different_lesions_in_the_same_field_are_not_duplicates(self, tmp_path):
        """Two images with the same dermoscope field but different lesions.

        This is the false-positive case the old perceptual-hash criterion was
        prone to: the field, the border and the background are identical, and
        only the lesion inside differs.
        """
        first = _write_jpeg(
            tmp_path / "a.jpg", _dermoscopy_frame((240, 280), seed=11), quality=95
        )
        second = _write_jpeg(
            tmp_path / "b.jpg", _dermoscopy_frame((360, 340), seed=12), quality=95
        )

        result = evaluate_pair(first, second)
        assert result["evaluated"] is True
        assert result["is_duplicate"] is False

    def test_the_consistency_threshold_is_the_documented_one(self):
        config = DenseMatchConfig()
        assert config.duplicate_consistency == 0.80
        assert config.min_patch_ncc == 0.80
        assert config.consistency_radius_px == 4.0

    def test_an_unreadable_image_is_reported_as_not_evaluated(self, tmp_path):
        """'Could not check' must never be reported as 'distinct'."""
        first = _write_jpeg(tmp_path / "a.jpg", _dermoscopy_frame((300, 300)))
        broken = tmp_path / "broken.jpg"
        broken.write_bytes(b"not an image")

        result = evaluate_pair(first, broken)
        assert result["evaluated"] is False
        assert result["is_duplicate"] is False
        assert result["location_consistency"] is None

    def test_flattening_removes_the_illumination_profile(self):
        """A brightness gradient must not change the flattened image much."""
        import cv2

        frame = _dermoscopy_frame((300, 300), seed=5).astype(np.float32)
        gradient = np.linspace(0.75, 1.25, frame.shape[0])[:, None, None]
        lit = np.clip(frame * gradient, 0, 255).astype(np.uint8)

        flat_dark = flatten_image(frame.astype(np.uint8))
        flat_lit = flatten_image(lit)

        # The flattened images should agree far better than the raw ones.
        raw_difference = float(np.abs(frame - lit).mean())
        flat_difference = float(np.abs(flat_dark - flat_lit).mean())
        assert flat_difference < raw_difference


# ---------------------------------------------------------------------------
# The real dataset
# ---------------------------------------------------------------------------
def _manifest_paths() -> dict[str, Path]:
    if not MANIFEST.is_file():
        return {}
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["image_id"]: ROOT / row["image_path"] for row in rows}


@pytest.fixture(scope="module")
def dataset_paths() -> dict[str, Path]:
    paths = _manifest_paths()
    if not paths:
        pytest.skip("the audited manifest is not available")
    return paths


def _require(paths: dict[str, Path], image_id: str) -> Path:
    path = paths.get(image_id)
    if path is None or not path.is_file():
        pytest.skip(f"{image_id} is not available in this checkout")
    return path


class TestConfirmedDuplicateIsDetected:
    def test_the_confirmed_cross_split_duplicate_is_detected(self, dataset_paths):
        """The pair the audit found must be caught by the new criterion."""
        path_a = _require(dataset_paths, CONFIRMED_PAIR[0])
        path_b = _require(dataset_paths, CONFIRMED_PAIR[1])

        result = evaluate_pair(path_a, path_b)
        assert result["evaluated"] is True
        assert result["is_duplicate"] is True
        assert result["location_consistency"] >= DenseMatchConfig().duplicate_consistency

    def test_the_old_criterion_missed_the_confirmed_pair(self, dataset_paths):
        """This is why the criterion was replaced - pin the regression."""
        path_a = _require(dataset_paths, CONFIRMED_PAIR[0])
        path_b = _require(dataset_paths, CONFIRMED_PAIR[1])

        hash_a = compute_perceptual_hash(path_a, 16)
        hash_b = compute_perceptual_hash(path_b, 16)
        distance = hamming_distance(hash_a, hash_b)

        # The legacy threshold was 4.
        assert distance > 4

    @pytest.mark.parametrize("pair", POSITIVE_CONTROL_PAIRS)
    def test_every_positive_control_is_detected(self, dataset_paths, pair):
        """The audit's positive controls are all same-lesion re-encodings."""
        path_a = _require(dataset_paths, pair[0])
        path_b = _require(dataset_paths, pair[1])

        result = evaluate_pair(path_a, path_b)
        assert result["evaluated"] is True
        assert result["is_duplicate"] is True


class TestSimilarBackgroundsAreNotDuplicates:
    """Visually different images that share a border and a background."""

    @pytest.mark.parametrize("pair", HARD_NEGATIVE_PAIRS)
    def test_a_shared_dermoscope_field_is_not_a_duplicate(self, dataset_paths, pair):
        path_a = _require(dataset_paths, pair[0])
        path_b = _require(dataset_paths, pair[1])

        result = evaluate_pair(path_a, path_b)
        assert result["evaluated"] is True
        assert result["is_duplicate"] is False

    def test_the_shared_field_pairs_are_close_in_the_blocking_stage(self, dataset_paths):
        """The hard negatives really are hard: the cheap stage nearly pairs them.

        If the blocking stage were not bringing these pairs together, the
        test above would pass trivially.
        """
        pair = HARD_NEGATIVE_PAIRS[0]
        path_a = _require(dataset_paths, pair[0])
        path_b = _require(dataset_paths, pair[1])

        descriptor_a = compute_blocking_descriptor(path_a, 16)
        descriptor_b = compute_blocking_descriptor(path_b, 16)
        distance = float(np.linalg.norm(descriptor_a - descriptor_b))

        # Close enough that the blocking stage proposes the pair ...
        assert distance <= 0.05
        # ... but the dense criterion still rejects it.
        flat_a = load_flattened_gray(path_a)
        flat_b = load_flattened_gray(path_b)
        scores = dense_match_scores(flat_a, flat_b)
        assert scores["location_consistency"] < DenseMatchConfig().duplicate_consistency


# ---------------------------------------------------------------------------
# The corrected manifest
# ---------------------------------------------------------------------------
class TestCorrectedManifest:
    def test_the_corrected_manifest_drops_exactly_the_duplicate(self):
        corrected = (
            ROOT
            / "reports"
            / "dataset_inspection"
            / "master_dataset_manifest_split_v1.1.csv"
        )
        if not corrected.is_file():
            pytest.skip("the corrected manifest has not been built")

        with corrected.open(encoding="utf-8", newline="") as handle:
            corrected_ids = {row["image_id"] for row in csv.DictReader(handle)}
        with MANIFEST.open(encoding="utf-8", newline="") as handle:
            original_ids = {row["image_id"] for row in csv.DictReader(handle)}

        assert original_ids - corrected_ids == {"ISIC_0029036"}
        assert corrected_ids <= original_ids

    def test_the_original_manifest_is_untouched(self):
        """The audited manifest is immutable evidence."""
        original = ROOT / "reports" / "dataset_inspection" / "master_dataset_manifest_split.csv"
        if not original.is_file():
            pytest.skip("the audited manifest is not available")

        with original.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        # Both records of the pair are still present - the original was not
        # edited in place.
        ids = {row["image_id"] for row in rows}
        assert "ISIC_0027027" in ids
        assert "ISIC_0029036" in ids
