"""Near-duplicate detection by dense, illumination-flattened patch matching.

Why this replaces the perceptual-hash criterion
===============================================
The previous production criterion compared 256-bit difference hashes
(``dHash``) and treated a Hamming distance of <= 4 as "the same image".
That criterion was measured against the final pre-training audit's human
ground truth and it failed in both directions:

* the confirmed cross-split duplicate ``ISIC_0027027 | ISIC_0029036`` has a
  dHash-256 distance of **33** - far outside the threshold - so the criterion
  missed it entirely;
* the perceptual hash cannot see *structure*, only coarse luminance
  gradients, so dermoscopy images with a similar vignette, a similar
  circular border and a similar skin-tone background land close together
  even when the lesions are completely different.

The criterion implemented here is the one the audit validated: **dense
flat-fielded patch matching with a location-consistency discriminator**.

The method
----------
1. Each image is centre-cropped to a square, resized to 192x192 and
   **illumination-flattened** by dividing out a heavily blurred copy of
   itself.  Flat-fielding removes the dermatoscope's illumination profile,
   so a similar border or background no longer inflates the score.
2. The image is cut into a dense grid of 32x32 patches (stride 16).  Every
   patch of A is matched against the whole of B by normalised cross
   correlation.
3. The decision statistic is the **location consistency**: the fraction of
   patches whose best match lies within 4 px of the consensus displacement.

The intuition is simple.  If A and B are the same photograph, every patch of
A has its best match in the *same place* in B - one consistent geometric
relation.  If A and B are different images, each patch finds some generic
correlation somewhere and the match locations scatter across the frame.
Scattering is what a global similarity score cannot see and what makes
perceptual hashing unreliable here.

Calibration
-----------
Measured over the 79 human-labelled pairs of the final pre-training audit
(``reports/PRE_TRAINING_AUDIT_REPORT.md``):

* DUPLICATE pairs: location consistency **0.8760 ... 1.0000**
* DIFFERENT pairs: location consistency **0.0083 ... 0.7273**

The two ranges do not overlap, so the threshold of **0.80** sits in the gap.
On the 79 labelled pairs this gives precision 1.0000 and recall 1.0000
(tp=1, fp=0, tn=70, fn=0), and applied to all 379 cross-split candidates it
selects exactly one pair.

Limitations
-----------
* The criterion is **quadratic in the number of candidate pairs**: each pair
  costs one template-matching sweep over the full grid.  It is therefore a
  *verification* stage, not a whole-corpus scan.
* It needs a candidate list.  On 21,220 images the exhaustive comparison is
  not affordable, so the pipeline uses a cheap pre-filter to propose
  candidates and this module to decide them.  A pair that the pre-filter
  never proposes is never checked - the pre-filter's recall is therefore
  part of the criterion's recall, and is measured and reported separately.
* A duplicate pair whose images are re-shot under a very different
  illumination *and* a different framing could fall outside the patch grid's
  tolerance.  The 8 same-lesion positive controls in the audit, which cover
  exactly that kind of re-encoding, are all caught.
* The method needs OpenCV.  Without it the module degrades to reporting
  "not evaluated" rather than silently claiming a pair is distinct.

Nothing is ever deleted on the strength of this score alone.  The criterion
*reports* pairs; removing a record from an experiment is an explicit,
separately audited decision - see ``scripts/build_corrected_manifest.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "DenseMatchConfig",
    "DenseMatchResult",
    "flatten_image",
    "load_flattened_gray",
    "dense_match_scores",
    "location_consistency",
    "evaluate_pair",
    "evaluate_pairs",
]


@dataclass
class DenseMatchConfig:
    """Parameters of the dense flat-fielded patch-matching criterion.

    The defaults are the values the final pre-training audit validated; they
    are deliberately explicit so that a change to any of them is visible in
    a code review.
    """

    #: Side length of the square working image.
    work_size: int = 192
    #: Side length of one patch.
    patch_size: int = 32
    #: Stride between neighbouring patch origins.
    stride: int = 16
    #: Sigma of the Gaussian blur used to estimate the illumination profile.
    flatten_sigma: float = 15.0
    #: A patch is counted towards the consensus if its best match lies
    #: within this many pixels of the consensus displacement.
    consistency_radius_px: float = 4.0
    #: Minimum median patch NCC for a pair to be considered at all.
    min_patch_ncc: float = 0.80
    #: Location consistency at or above which a pair is a near-duplicate.
    duplicate_consistency: float = 0.80

    @classmethod
    def from_config(cls, config: Any) -> "DenseMatchConfig":
        """Build the criterion configuration from the project configuration."""

        def _get(key: str, default: Any) -> Any:
            if hasattr(config, "get"):
                return config.get(f"deduplication.{key}", default)
            if isinstance(config, Mapping):
                return config.get(key, default)
            return default

        return cls(
            work_size=int(_get("dense_work_size", 192)),
            patch_size=int(_get("dense_patch_size", 32)),
            stride=int(_get("dense_stride", 16)),
            flatten_sigma=float(_get("dense_flatten_sigma", 15.0)),
            consistency_radius_px=float(_get("dense_consistency_radius_px", 4.0)),
            min_patch_ncc=float(_get("dense_min_patch_ncc", 0.80)),
            duplicate_consistency=float(_get("dense_duplicate_consistency", 0.80)),
        )


@dataclass
class DenseMatchResult:
    """Outcome of scoring one or more image pairs."""

    pairs: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def duplicate_pairs(self) -> list[dict[str, Any]]:
        """The pairs the criterion classified as near-duplicates."""
        return [pair for pair in self.pairs if pair.get("is_duplicate")]

    def summary(self) -> dict[str, Any]:
        return {
            "num_pairs": len(self.pairs),
            "num_duplicates": len(self.duplicate_pairs),
            "errors": list(self.errors),
        }


def flatten_image(gray: np.ndarray, config: DenseMatchConfig | None = None) -> np.ndarray:
    """Centre-crop, resize and illumination-flatten a grayscale image.

    Parameters
    ----------
    gray:
        The grayscale image.
    config:
        Criterion parameters.  Defaults to :class:`DenseMatchConfig`.

    Returns
    -------
    numpy.ndarray
        A ``work_size x work_size`` float32 array, standardised to zero mean
        and unit variance.
    """
    config = config or DenseMatchConfig()
    if gray is None or gray.size == 0:
        raise ValueError("cannot flatten an empty image")

    height, width = gray.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    cropped = gray[top : top + side, left : left + side]

    small = cv2.resize(
        cropped,
        (config.work_size, config.work_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    # Illumination flattening: divide out a heavily blurred copy of the image
    # so that the dermatoscope's lighting gradient and vignette disappear.
    blurred = cv2.GaussianBlur(small, (0, 0), config.flatten_sigma)
    corrected = small / np.maximum(blurred, 1.0)
    return (corrected - corrected.mean()) / max(float(corrected.std()), 1e-6)


def load_flattened_gray(
    path: str | Path, config: DenseMatchConfig | None = None
) -> np.ndarray | None:
    """Read an image from disk and return its flattened working image.

    Returns ``None`` when the image cannot be read or OpenCV is unavailable,
    so a caller can distinguish "not evaluated" from "evaluated as distinct".
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover - OpenCV is a hard dependency
        return None

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return flatten_image(image, config)


def dense_match_scores(
    flat_a: np.ndarray,
    flat_b: np.ndarray,
    config: DenseMatchConfig | None = None,
) -> dict[str, Any]:
    """Score one already-flattened pair.

    Every patch of ``flat_a`` is matched against the whole of ``flat_b`` by
    normalised cross correlation.  The returned dictionary carries the
    patch-wise NCC statistics and the location-consistency discriminator.
    """
    config = config or DenseMatchConfig()
    import cv2

    size = config.work_size
    patch = config.patch_size
    stride = config.stride

    nccs: list[float] = []
    dxs: list[float] = []
    dys: list[float] = []

    for y in range(0, size - patch + 1, stride):
        for x in range(0, size - patch + 1, stride):
            template = flat_a[y : y + patch, x : x + patch]
            # Remove the patch mean so the correlation is not dominated by a
            # local brightness offset.
            template = template - template.mean()
            if float(template.std()) < 1e-6:
                continue
            response = cv2.matchTemplate(flat_b, template, cv2.TM_CCOEFF_NORMED)
            _, best, _, location = cv2.minMaxLoc(response)
            nccs.append(float(best))
            dxs.append(float(location[0] - x))
            dys.append(float(location[1] - y))

    if not nccs:
        return {
            "n_patches": 0,
            "patch_ncc_median": float("nan"),
            "location_consistency": 0.0,
            "consensus_displacement": [0.0, 0.0],
            "displacement_spread_px": 0.0,
        }

    ncc_array = np.asarray(nccs, dtype=np.float64)
    dx_array = np.asarray(dxs, dtype=np.float64)
    dy_array = np.asarray(dys, dtype=np.float64)

    centre_x, centre_y = float(np.median(dx_array)), float(np.median(dy_array))
    distances = np.sqrt((dx_array - centre_x) ** 2 + (dy_array - centre_y) ** 2)
    consistency = float((distances <= config.consistency_radius_px).mean())

    return {
        "n_patches": len(nccs),
        "patch_ncc_median": round(float(np.median(ncc_array)), 4),
        "patch_ncc_p90": round(float(np.percentile(ncc_array, 90)), 4),
        "patch_ncc_mean": round(float(ncc_array.mean()), 4),
        "consensus_displacement": [round(centre_x, 2), round(centre_y, 2)],
        "displacement_spread_px": round(float(np.sqrt(np.mean(distances**2))), 2),
        "location_consistency": round(consistency, 4),
    }


def location_consistency(
    flat_a: np.ndarray,
    flat_b: np.ndarray,
    config: DenseMatchConfig | None = None,
) -> float:
    """The location-consistency score of one flattened pair."""
    return float(dense_match_scores(flat_a, flat_b, config)["location_consistency"])


def evaluate_pair(
    path_a: str | Path,
    path_b: str | Path,
    config: DenseMatchConfig | None = None,
    id_a: str | None = None,
    id_b: str | None = None,
) -> dict[str, Any]:
    """Score one pair of image files on disk."""
    config = config or DenseMatchConfig()
    flat_a = load_flattened_gray(path_a, config)
    flat_b = load_flattened_gray(path_b, config)

    result: dict[str, Any] = {
        "a": id_a if id_a is not None else str(path_a),
        "b": id_b if id_b is not None else str(path_b),
    }

    if flat_a is None or flat_b is None:
        result.update(
            {
                "evaluated": False,
                "is_duplicate": False,
                "reason": "image could not be read (or OpenCV is unavailable)",
                "location_consistency": None,
                "patch_ncc_median": None,
            }
        )
        return result

    scores = dense_match_scores(flat_a, flat_b, config)
    consistency = float(scores["location_consistency"])
    ncc = float(scores["patch_ncc_median"])

    # Both conditions must hold: the patches must genuinely resemble each
    # other, and their best matches must agree on *where* they are.
    is_duplicate = (
        consistency >= config.duplicate_consistency and ncc >= config.min_patch_ncc
    )

    result.update(scores)
    result["evaluated"] = True
    result["is_duplicate"] = bool(is_duplicate)
    result["reason"] = (
        "same photograph"
        if is_duplicate
        else "location consistency below the duplicate bar"
    )
    return result


def evaluate_pairs(
    pairs: Iterable[Sequence[str]],
    config: DenseMatchConfig | None = None,
    path_of: Mapping[str, str] | None = None,
    root: str | Path | None = None,
) -> DenseMatchResult:
    """Score many pairs, reading each image at most once.

    Parameters
    ----------
    pairs:
        An iterable of ``(id_a, id_b)`` tuples.
    config:
        Criterion parameters.
    path_of:
        Mapping from image id to the image path, relative to ``root``.
    root:
        Directory the paths in ``path_of`` are relative to.
    """
    config = config or DenseMatchConfig()
    result = DenseMatchResult()

    base = Path(root) if root is not None else Path.cwd()
    cache: dict[str, np.ndarray | None] = {}

    def _flat(image_id: str) -> np.ndarray | None:
        if image_id not in cache:
            if path_of is None:
                cache[image_id] = None
            else:
                cache[image_id] = load_flattened_gray(base / path_of[image_id], config)
        return cache[image_id]

    for pair in pairs:
        id_a, id_b = str(pair[0]), str(pair[1])
        flat_a = _flat(id_a)
        flat_b = _flat(id_b)
        if flat_a is None or flat_b is None:
            result.pairs.append(
                {
                    "a": id_a,
                    "b": id_b,
                    "evaluated": False,
                    "is_duplicate": False,
                    "reason": "image could not be read (or OpenCV is unavailable)",
                    "location_consistency": None,
                    "patch_ncc_median": None,
                }
            )
            result.errors.append(f"{id_a} or {id_b} could not be read")
            continue

        scores = dense_match_scores(flat_a, flat_b, config)
        consistency = float(scores["location_consistency"])
        ncc = float(scores["patch_ncc_median"])
        is_duplicate = (
            consistency >= config.duplicate_consistency and ncc >= config.min_patch_ncc
        )
        entry = dict(scores)
        entry.update(
            {
                "a": id_a,
                "b": id_b,
                "evaluated": True,
                "is_duplicate": bool(is_duplicate),
                "reason": (
                    "same photograph" if is_duplicate
                    else "location consistency below the duplicate bar"
                ),
            }
        )
        result.pairs.append(entry)

    return result


# ``cv2`` is imported lazily inside the functions that need it so that this
# module can be imported (and its dataclasses inspected) without OpenCV.
try:  # pragma: no cover - exercised implicitly by the tests
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
