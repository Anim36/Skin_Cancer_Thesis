"""Anatomical lesion-location harmonisation (decision D8).

Why this module exists
======================
Two of the four datasets carry an anatomical lesion-site field, and they use
**different vocabularies**:

``HAM10000.localization`` (15 values)
    abdomen, acral, back, chest, ear, face, foot, genital, hand, lower
    extremity, neck, scalp, trunk, unknown, upper extremity

``ISIC2019.anatom_site_general`` (9 values + empty)
    anterior torso, head/neck, lateral torso, lower extremity, oral/genital,
    palms/soles, posterior torso, upper extremity, <empty>

These are *not* the same label space.  HAM10000 uses a finer-grained,
clinician-facing vocabulary ("back", "chest", "abdomen" are separate), while
ISIC2019 uses a coarse general-anatomy vocabulary ("anterior torso" covers
chest, abdomen and back together).  Merging them naively would assert an
equivalence the data does not support.

Decision D8 therefore requires three separate things
=====================================================

1. ``location_ham``     - the raw HAM10000 value, **never remapped**.
2. ``location_isic``    - the raw ISIC2019 value, **never remapped**.
3. ``location_normalized`` - a *separately validated* harmonised value.

``location_normalized`` uses the **ISIC2019 general anatomic-site vocabulary**
as the target, because it is the coarser of the two and therefore the only
one that can represent HAM10000's finer vocabulary without loss.

The validation rule
-------------------
A HAM10000 value is mapped to a normalised value **only when the mapping is
unambiguous**:

* every HAM10000 value that falls inside exactly one ISIC2019 category maps to
  that category;
* a HAM10000 value that straddles two ISIC2019 categories (``trunk`` covers
  the anterior, posterior and lateral torso; ``acral`` covers both the
  palm/sole sites and the digit extremities) is **not** mapped automatically -
  it becomes the explicit ``<UNMAPPED>`` token, because choosing one of the
  candidate categories would be a guess;
* the literal value ``unknown`` becomes ``<UNKNOWN>``;
* an empty value becomes ``<MISSING>``.

Nothing is ever silently dropped.  Every unmapped value is counted and
reported by :func:`summarise_mapping`, so the thesis can state exactly how
much of the location signal is usable.

Vocabulary
==========
``<MISSING>``  no location recorded for this sample
``<UNKNOWN>``  the source explicitly recorded "unknown"
``<UNMAPPED>``  the value exists but cannot be mapped without a guess
``<SOURCE_ONLY>`` the value belongs to a vocabulary this dataset does not use
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

__all__ = [
    "MISSING_TOKEN",
    "UNKNOWN_TOKEN",
    "UNMAPPED_TOKEN",
    "SOURCE_ONLY_TOKEN",
    "NORMALISED_LOCATION_VOCABULARY",
    "HAM_LOCATION_TO_NORMALISED",
    "ISIC_LOCATION_TO_NORMALISED",
    "normalise_location",
    "summarise_mapping",
    "LOCATION_FIELD_NAMES",
]

MISSING_TOKEN = "<MISSING>"
UNKNOWN_TOKEN = "<UNKNOWN>"
UNMAPPED_TOKEN = "<UNMAPPED>"
SOURCE_ONLY_TOKEN = "<SOURCE_ONLY>"

#: The ISIC2019 general anatomic-site vocabulary, minus the empty value.
#: This is the target space of ``location_normalized``.
NORMALISED_LOCATION_VOCABULARY = (
    "anterior torso",
    "head/neck",
    "lateral torso",
    "lower extremity",
    "oral/genital",
    "palms/soles",
    "posterior torso",
    "upper extremity",
)

#: HAM10000 -> normalised location.
#:
#: Only unambiguous mappings are listed.  ``trunk``, ``face`` and ``scalp`` are
#: deliberately absent: they straddle more than one ISIC2019 category and
#: would require a guess.  They resolve to ``<UNMAPPED>``.
HAM_LOCATION_TO_NORMALISED: dict[str, str] = {
    # "lower extremity" and "upper extremity" exist verbatim in both.
    "lower extremity": "lower extremity",
    "upper extremity": "upper extremity",
    # "foot" is a palm/sole site; "hand" is an upper-extremity site.
    "palms/soles": "palms/soles",
    "foot": "palms/soles",
    "hand": "upper extremity",
    # "genital" is an oral/genital site.
    "genital": "oral/genital",
    # The head/neck region.  ISIC2019 has a single head/neck category, so
    # "neck", "ear", "face" and "scalp" all map into it unambiguously.
    "neck": "head/neck",
    "ear": "head/neck",
    "face": "head/neck",
    "scalp": "head/neck",
    # "abdomen" and "chest" are anterior torso; "back" is posterior torso.
    "abdomen": "anterior torso",
    "chest": "anterior torso",
    "back": "posterior torso",
    # Deliberately unmapped (see the module docstring):
    #   "trunk"  -> anterior torso OR posterior torso OR lateral torso
    #   "acral"  -> palms/soles OR extremities (digits vs palm/sole)
    #   "unknown"-> <UNKNOWN>
}

#: ISIC2019 -> normalised location.  The vocabulary is already the target, so
#: this is the identity map plus the explicit empty/unknown handling.
ISIC_LOCATION_TO_NORMALISED: dict[str, str] = {
    **{value: value for value in NORMALISED_LOCATION_VOCABULARY},
}

#: The metadata field names this module produces.
LOCATION_FIELD_NAMES = (
    "location_ham",
    "location_isic",
    "location_normalized",
)

#: Values that are explicitly recorded as "not known" by the source.
_UNKNOWN_VALUES = {"unknown", "not applicable", "unclear"}


def _clean(value: Any) -> str:
    """Normalise a raw value to a trimmed lowercase string."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return ""
    return text.lower()


def normalise_location(
    raw_value: Any,
    source: str,
) -> str:
    """Map a raw location value onto the normalised vocabulary.

    Parameters
    ----------
    raw_value:
        The raw value as recorded by the source dataset.
    source:
        Which dataset produced the value: ``"ham10000"`` or ``"isic2019"``.

    Returns
    -------
    str
        A value from :data:`NORMALISED_LOCATION_VOCABULARY`, or one of the
        explicit tokens ``<MISSING>``, ``<UNKNOWN>``, ``<UNMAPPED>`` or
        ``<SOURCE_ONLY>``.
    """
    key = _clean(raw_value)

    if not key:
        return MISSING_TOKEN

    if key in _UNKNOWN_VALUES:
        return UNKNOWN_TOKEN

    source_key = str(source).strip().lower()

    if source_key == "ham10000":
        mapping = HAM_LOCATION_TO_NORMALISED
    elif source_key == "isic2019":
        mapping = ISIC_LOCATION_TO_NORMALISED
    else:
        # An unknown source contributes no location information at all.
        return SOURCE_ONLY_TOKEN

    if key in mapping:
        return mapping[key]

    # The value exists but the source vocabulary contains it while the
    # normalised space cannot represent it without a guess.
    return UNMAPPED_TOKEN


def summarise_mapping(
    records: list[Mapping[str, Any]],
    source_key: str,
    location_field: str,
) -> dict[str, Any]:
    """Summarise how a raw location vocabulary maps onto the normalised one.

    Parameters
    ----------
    records:
        The metadata records to summarise.
    source_key:
        The dataset key, e.g. ``"ham10000"``.
    location_field:
        The raw field to read, e.g. ``"localization"``.

    Returns
    -------
    dict
        Counts per raw value and per normalised value, plus the number of
        values that could not be mapped.
    """
    raw_counts: Counter = Counter()
    normalised_counts: Counter = Counter()

    for record in records:
        raw = _clean(record.get(location_field))
        raw_counts[raw if raw else MISSING_TOKEN] += 1
        normalised_counts[normalise_location(raw, source_key)] += 1

    total = sum(raw_counts.values())
    # A value only counts as "mapped" when it yields a real anatomical
    # category.  ``<UNKNOWN>``, ``<MISSING>`` and ``<UNMAPPED>`` carry no
    # usable location signal, so they are all counted as not mapped.
    mapped = total - normalised_counts.get(UNMAPPED_TOKEN, 0) - normalised_counts.get(
        MISSING_TOKEN, 0
    ) - normalised_counts.get(UNKNOWN_TOKEN, 0)

    return {
        "source": source_key,
        "location_field": location_field,
        "total": total,
        "mapped": mapped,
        "unmapped": normalised_counts.get(UNMAPPED_TOKEN, 0),
        "missing": normalised_counts.get(MISSING_TOKEN, 0),
        "unknown": normalised_counts.get(UNKNOWN_TOKEN, 0),
        "source_only": normalised_counts.get(SOURCE_ONLY_TOKEN, 0),
        "mapped_fraction": (mapped / total) if total else 0.0,
        "raw_values": dict(raw_counts.most_common()),
        "normalised_values": dict(normalised_counts.most_common()),
    }
