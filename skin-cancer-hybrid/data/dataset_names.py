"""Canonical dataset identifiers and safe name normalisation.

Why this module exists
======================
The project names the same dataset in several places, and those places do not
all use the same spelling:

* the **loader registry** (:mod:`data.loaders`) keys the datasets in lower
  case: ``ham10000``, ``isic2018``, ``isic2019``, ``pad_ufes20``;
* the **audited manifest** stores the dataset column in upper case:
  ``HAM10000``, ``ISIC2019``;
* the **metadata source specs** (:mod:`data.metadata_join`) use the
  manifest's own spelling: ``HAM10000``, ``ISIC2019``;
* the **configuration** may name a dataset in either case.

A join that compares these strings with ``==`` therefore matches **zero
rows** whenever the two sides disagree on case, and the join then reports
"no clinical annotation row" for every row while looking, at a glance, like
a missing metadata file.  That is a silent-failure mode: the pipeline keeps
running, the metadata branch quietly goes empty, and the model is trained
without clinical metadata.

This module removes the ambiguity by giving every dataset exactly one
**canonical identifier** and by normalising *only* dataset identifiers.

Guarantees
==========
1. **The original spelling is preserved.**  Normalisation never rewrites a
   manifest column; it only produces a lookup key.  The manifest's own
   ``dataset`` values are carried through the join untouched.
2. **Only dataset identifiers are normalised.**  The function is never
   applied to clinical values, image identifiers or labels.
3. **Unknown names are detected, not guessed.**  A name that is not in the
   registry is reported as unknown; it is never mapped onto a different
   dataset.
4. **Nothing is silently discarded.**  Unmatched rows are counted and
   reported.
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


#: The canonical, lower-case identifier of every dataset in the project.
#:
#: This is the single source of truth.  It mirrors the loader registry in
#: :mod:`data.loaders`, which is the component that actually reads the raw
#: data from disk.
CANONICAL_DATASETS: tuple[str, ...] = (
    "ham10000",
    "isic2018",
    "isic2019",
    "pad_ufes20",
)


def canonical_dataset_key(name: Any) -> str:
    """Return the lookup key for a dataset name.

    The key is the lower-cased name with separators removed, so
    ``"ISIC2019"``, ``"isic2019"``, ``"ISIC 2019"`` and ``"isic_2019"`` all
    resolve to the same key ``"isic2019"``.

    This function is deliberately *total*: it never raises and never
    guesses.  An unknown name simply produces a key that is not in
    :data:`CANONICAL_DATASETS`, and the caller decides what to do with it.
    """
    text = str(name).strip().lower()
    # Remove the separators that the different sources use.
    for separator in (" ", "-", "_", "."):
        text = text.replace(separator, "")
    return text


def is_known_dataset(name: Any) -> bool:
    """Return whether the name resolves to a known dataset."""
    return canonical_dataset_key(name) in CANONICAL_DATASETS


def normalise_dataset_name(name: Any) -> str | None:
    """Return the canonical dataset identifier, or ``None`` when unknown.

    ``None`` means "this name does not correspond to any dataset in the
    project".  It is never a guess and never a fallback.
    """
    key = canonical_dataset_key(name)
    return key if key in CANONICAL_DATASETS else None


@dataclass(frozen=True)
class DatasetNameResolution:
    """The outcome of resolving a set of dataset names.

    Attributes
    ----------
    canonical:
        Maps every *known* spelling onto its canonical identifier.
    unknown:
        The spellings that do not resolve to any known dataset, sorted.
    """

    canonical: dict[str, str]
    unknown: tuple[str, ...]

    @property
    def has_unknown(self) -> bool:
        """Whether at least one spelling could not be resolved."""
        return bool(self.unknown)

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical": dict(self.canonical),
            "unknown": list(self.unknown),
        }


def build_dataset_name_index(
    names: Iterable[Any],
    extra_aliases: Mapping[str, str] | None = None,
) -> DatasetNameResolution:
    """Build the lookup index for a collection of dataset spellings.

    Parameters
    ----------
    names:
        The dataset spellings to resolve.  Every distinct spelling is
        recorded, including the unknown ones.
    extra_aliases:
        Optional additional ``spelling -> canonical`` mappings.  A spelling
        that is already known is never overridden; an alias that resolves to
        a canonical name outside :data:`CANONICAL_DATASETS` is rejected.

    Returns
    -------
    DatasetNameResolution
        The canonical mapping and the list of unresolved spellings.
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
                f"The alias {spelling!r} points at {target!r}, which is not a "
                f"known dataset.  Known datasets: {list(CANONICAL_DATASETS)}"
            )
        if spelling in canonical:
            # A known spelling is never overridden.
            continue
        canonical[spelling] = resolved_target

    return DatasetNameResolution(
        canonical=canonical,
        unknown=tuple(sorted(unknown)),
    )
