
"""Canonical dataset identifiers and safe name normalisation.

All dataset names resolve to the canonical identifiers used by the loader
registry. Original manifest values are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "CANONICAL_DATASETS",
    "DatasetNameResolution",
    "canonical_dataset_key",
    "normalise_dataset_name",
    "is_known_dataset",
    "build_dataset_name_index",
]


#: Canonical identifiers used by the dataset loader registry.
CANONICAL_DATASETS: tuple[str, ...] = (
    "ham10000",
    "isic2018",
    "isic2019",
    "pad_ufes20",
)

# Normalised lookup keys map to the exact canonical loader identifiers.
_DATASET_ALIASES: dict[str, str] = {
    "ham10000": "ham10000",
    "isic2018": "isic2018",
    "isic2019": "isic2019",
    "padufes20": "pad_ufes20",
}


def canonical_dataset_key(name: Any) -> str:
    """Return a separator-insensitive, lowercase dataset lookup key.

    Examples:
        HAM10000  -> ham10000
        ISIC 2019 -> isic2019
        isic_2019 -> isic2019
        pad_ufes20 -> padufes20
        PAD-UFES-20 -> padufes20
    """
    if name is None:
        return ""

    text = str(name).strip().lower()

    for separator in (" ", "-", "_", "."):
        text = text.replace(separator, "")

    return text


def normalise_dataset_name(name: Any) -> str | None:
    """Return the canonical dataset identifier, or None if unknown."""
    key = canonical_dataset_key(name)
    return _DATASET_ALIASES.get(key)


def is_known_dataset(name: Any) -> bool:
    """Return whether the supplied name identifies a supported dataset."""
    return normalise_dataset_name(name) is not None


@dataclass(frozen=True)
class DatasetNameResolution:
    """Resolution result for a collection of dataset name spellings."""

    canonical: dict[str, str]
    unknown: tuple[str, ...]

    @property
    def has_unknown(self) -> bool:
        """Whether at least one spelling could not be resolved."""
        return bool(self.unknown)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "canonical": dict(self.canonical),
            "unknown": list(self.unknown),
        }


def build_dataset_name_index(
    names: Iterable[Any],
    extra_aliases: Mapping[str, str] | None = None,
) -> DatasetNameResolution:
    """Build a lookup index for dataset spellings.

    Unknown names are retained in the result rather than silently discarded.
    Extra aliases must point to a valid canonical dataset.
    """
    canonical: dict[str, str] = {}
    unknown: list[str] = []

    def _register(spelling: Any) -> None:
        text = str(spelling)

        if text in canonical or text in unknown:
            return

        resolved = normalise_dataset_name(text)

        if resolved is None:
            unknown.append(text)
        else:
            canonical[text] = resolved

    for name in names:
        _register(name)

    for spelling, target in (extra_aliases or {}).items():
        resolved_target = normalise_dataset_name(target)

        if resolved_target is None:
            raise ValueError(
                f"The alias {spelling!r} points at {target!r}, which is not "
                f"a known dataset. Known datasets: "
                f"{list(CANONICAL_DATASETS)}"
            )

        if spelling in canonical:
            # Never override an already-resolved spelling.
            continue

        canonical[spelling] = resolved_target

        # If this spelling was previously marked unknown, remove it.
        if spelling in unknown:
            unknown.remove(spelling)

    return DatasetNameResolution(
        canonical=canonical,
        unknown=tuple(sorted(unknown)),
    )
