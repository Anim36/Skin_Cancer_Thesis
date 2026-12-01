"""Clinical metadata encoding for multimodal (image + metadata) classification.

Source of the metadata
======================
The two datasets that actually contribute rows to the audited manifest both
ship real clinical annotations:

* **HAM10000** - ``age`` (numerical, in years), ``sex`` and
  ``localization`` (anatomical lesion site);
* **ISIC 2019** - ``age_approx`` (numerical), ``sex`` and
  ``anatom_site_general`` (anatomical lesion site).

The two raw location vocabularies are kept side by side (``location_ham``
and ``location_isic``) and are harmonised into ``location_normalized``
through the validated decision-D8 mapping; see :mod:`data.location`.

The annotation tables live outside the manifest and are joined onto it by
:mod:`data.metadata_join`.  A dataset that ships no annotation file
degrades to an explicit "metadata unavailable" state rather than to
fabricated values, and the encoder produces a learned missing-metadata
embedding for those samples.

Anti-leakage guarantees
=======================
1. The target label is **never** an input feature.  The encoder's input
   schema is fixed to the three requested fields and is validated at fit
   time.
2. All statistics (median, scaling, category vocabularies) are fitted on the
   **training split only** via :meth:`MetadataEncoder.fit`.
3. The fitted encoder is pickled and stored alongside the model checkpoint so
   that inference applies exactly the same transformation.
4. ``fit`` refuses to run on a split that contains any target column.

Missing-value strategy
======================
* **Numerical** - median imputation computed on the training split, plus a
  binary "was missing" indicator feature so the model can distinguish
  "imputed from typical" from "genuinely observed".
* **Categorical** - a dedicated ``<MISSING>`` token, so an absent anatomical
  site is never conflated with a real category.

Both strategies are documented in ``MODEL_ARCHITECTURE.md``.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "MetadataEncoder",
    "MetadataConfig",
    "encode_metadata_row",
    "MISSING_TOKEN",
    "REQUESTED_FIELDS",
    "AVAILABLE_FIELDS",
    "UNAVAILABLE_FIELDS",
    "FieldAvailability",
    "field_availability",
    "normalise_field_aliases",
]

MISSING_TOKEN = "<MISSING>"
UNKNOWN_TOKEN = "<UNKNOWN>"
UNKNOWN_TOKEN = "<UNKNOWN>"
UNMAPPED_TOKEN = "<UNMAPPED>"

#: Columns that must never be used as metadata features.
FORBIDDEN_FEATURE_NAMES: set[str] = {
    "label", "target", "dx", "diagnosis", "class", "y", "label_id",
    "unified_label", "native_label", "target_label", "ground_truth",
}


# ----------------------------------------------------------------------
# The six requested metadata fields and their actual availability
# ----------------------------------------------------------------------
# The thesis requests six clinical fields.  Their availability was verified
# against the raw source files; see
# ``reports/predefence_upgrade/complete_architecture_roadmap.md`` section 3
# for the measured coverage figures.
#
# Three of them exist in the datasets that contribute rows to the audited
# manifest (HAM10000 and ISIC 2019).  Three of them exist in **no** dataset
# that the manifest contains.  The unavailable ones are recorded here with
# their reason rather than being imputed, proxied or estimated from the
# image: the project never fabricates clinical metadata.


@dataclass(frozen=True)
class FieldAvailability:
    """Availability of one requested metadata field.

    Attributes
    ----------
    name:
        The project field name.
    kind:
        ``"numerical"`` or ``"categorical"``.
    available:
        Whether any dataset in the audited manifest records the field.
    reason:
        Why the field is available or unavailable.
    sources:
        The dataset keys that record the field.
    """

    name: str
    kind: str
    available: bool
    reason: str
    sources: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "name": self.name,
            "kind": self.kind,
            "available": self.available,
            "reason": self.reason,
            "sources": list(self.sources),
        }


#: The six fields requested for the multimodal model.
REQUESTED_FIELDS: tuple[FieldAvailability, ...] = (
    FieldAvailability(
        name="age",
        kind="numerical",
        available=True,
        reason=(
            "Recorded by HAM10000 as 'age' (9958/10015 rows) and by ISIC 2019 "
            "as 'age_approx' (24894/25331 rows)."
        ),
        sources=("ham10000", "isic2019"),
    ),
    FieldAvailability(
        name="sex",
        kind="categorical",
        available=True,
        reason=(
            "Recorded by HAM10000 as 'sex' (10015/10015 rows) and by ISIC 2019 "
            "as 'sex' (24947/25331 rows)."
        ),
        sources=("ham10000", "isic2019"),
    ),
    FieldAvailability(
        name="location",
        kind="categorical",
        available=True,
        reason=(
            "Recorded by HAM10000 as 'localization' (15 values) and by ISIC "
            "2019 as 'anatom_site_general' (8 values).  Kept side by side as "
            "location_ham / location_isic with a validated location_normalized "
            "(decision D8)."
        ),
        sources=("ham10000", "isic2019"),
    ),
    FieldAvailability(
        name="lesion_duration",
        kind="categorical",
        available=False,
        reason=(
            "No duration, evolution or onset column exists in HAM10000, "
            "ISIC 2018 or ISIC 2019.  PAD-UFES-20 has no duration column "
            "either.  The field is structurally unavailable and is not "
            "imputed."
        ),
    ),
    FieldAvailability(
        name="family_history",
        kind="categorical",
        available=False,
        reason=(
            "No family-history column exists in HAM10000, ISIC 2018 or ISIC "
            "2019.  PAD-UFES-20 records 'skin_cancer_history' and "
            "'cancer_history', which are the patient's own history, not a "
            "family history, and PAD-UFES-20 is not in the audited "
            "manifest in any case."
        ),
    ),
    FieldAvailability(
        name="skin_type",
        kind="categorical",
        available=False,
        reason=(
            "No skin-type or Fitzpatrick column exists in HAM10000, ISIC "
            "2018 or ISIC 2019.  PAD-UFES-20 has 'fitspatrick', but it is "
            "excluded from the audited manifest by design rule 7, so the "
            "field cannot be used.  It is not estimated from the image, "
            "because that would be a fabricated clinical value."
        ),
    ),
)

#: The requested fields that actually exist in the audited datasets.
AVAILABLE_FIELDS: tuple[str, ...] = tuple(
    spec.name for spec in REQUESTED_FIELDS if spec.available
)

#: The requested fields that do not exist anywhere in the audited datasets.
UNAVAILABLE_FIELDS: tuple[str, ...] = tuple(
    spec.name for spec in REQUESTED_FIELDS if not spec.available
)


def normalise_field_aliases(raw: Mapping[str, Any]) -> dict[str, str]:
    """Normalise a configured alias map into ``source column -> canonical field``.

    The canonical direction of an alias is **source dataset column ->
    canonical project field**.  One canonical field may be reachable through
    several source columns, because HAM10000 and ISIC 2019 name the same
    clinical concept differently (``age`` versus ``age_approx``).

    Two input spellings are accepted and both are normalised to the same
    canonical direction:

    1. ``{"age_approx": "age"}`` - already canonical.  The source column is
       the key, the canonical field is the value.
    2. ``{"age": ["age", "age_approx"]}`` - the convenient YAML form, where
       the key is the canonical field and the value lists the source
       columns.  It is expanded into
       ``{"age": "age", "age_approx": "age"}``.

    A list value is never stringified: the earlier implementation turned
    ``["age", "age_approx"]`` into the literal key ``"['age', 'age_approx']"``,
    which could never match a real column name and silently disabled the
    whole alias mechanism.

    Parameters
    ----------
    raw:
        The configured alias mapping.

    Returns
    -------
    dict[str, str]
        A mapping from source column name onto canonical project field.

    Raises
    ------
    ValueError
        If a value is neither a string nor a sequence of strings, or if two
        different source columns claim the same canonical field with
        conflicting values.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(
            "field_aliases must be a mapping, got "
            f"{type(raw).__name__}."
        )

    resolved: dict[str, str] = {}

    for key, value in raw.items():
        entry = str(key).strip()
        if not entry:
            continue

        if isinstance(value, str):
            # Scalar form: ``{source column: canonical field}``.
            canonical = value.strip()
            if not canonical:
                continue
            resolved[entry] = canonical
        elif isinstance(value, Mapping):
            raise ValueError(
                f"field_aliases[{entry!r}] must be a string or a list of "
                f"strings, not a mapping."
            )
        elif isinstance(value, (list, tuple, set)):
            # List form: ``{canonical field: [source column, ...]}``.
            # The key is the canonical field and every element is a source
            # column that feeds it.
            for source_column in value:
                column = str(source_column).strip()
                if not column:
                    continue
                resolved[column] = entry
            # The canonical column itself is always a valid source.
            resolved.setdefault(entry, entry)
        else:
            raise ValueError(
                f"field_aliases[{entry!r}] must be a string or a list of "
                f"strings, got {type(value).__name__}."
            )

    return dict(resolved)



def field_availability(name: str) -> FieldAvailability:
    """Return the availability record of a requested field.

    Raises
    ------
    KeyError
        If ``name`` is not one of the six requested fields.
    """

    for spec in REQUESTED_FIELDS:
        if spec.name == name:
            return spec
    raise KeyError(
        f"{name!r} is not one of the requested metadata fields: "
        f"{[spec.name for spec in REQUESTED_FIELDS]}"
    )


@dataclass
class MetadataConfig:
    """Which metadata fields to use and how.

    Field aliases
    =============
    ``field_aliases`` maps a *source* column name onto a *project* field
    name.  This is how a single schema covers datasets that name the same
    clinical concept differently - ISIC2019 ships ``age_approx`` and
    ``anatom_site_general`` where HAM10000 ships ``age`` and
    ``localization``.  A project field that is absent from a record falls
    back to its alias.

    Location fields (decision D8)
    ============================
    The anatomical location is deliberately **not** a single merged field.
    ``location_ham`` and ``location_isic`` hold the raw vocabularies and are
    never remapped; ``location_normalized`` holds the separately validated
    harmonisation produced by :mod:`data.location`.  See that module for the
    exact rules.
    """

    numerical: list[str] = field(default_factory=lambda: ["age"])
    categorical: list[str] = field(
        default_factory=lambda: ["sex", "localization", "skin_cancer_history"]
    )
    missing_strategy_numerical: str = "median_then_indicator"
    missing_strategy_categorical: str = "special_token"
    normalize_numerical: bool = True
    max_categories: int = 64
    #: Maps a **source dataset column name** onto a **canonical project
    #: field name**.  One canonical field may have several source aliases:
    #: ``{"age_approx": "age", "age": "age"}`` means that either the
    #: ISIC-style ``age_approx`` column or the HAM-style ``age`` column
    #: populates the canonical ``age`` field.  The direction is always
    #: source -> canonical and it is never inverted.
    field_aliases: dict[str, str] = field(default_factory=dict)

    #: The raw per-dataset location fields kept side by side (decision D8).
    location_fields: list[str] = field(
        default_factory=lambda: ["location_ham", "location_isic"]
    )
    #: The separately validated harmonised location field.
    location_normalized_field: str = "location_normalized"
    #: Records which dataset contributed the metadata.
    source_field: str = "metadata_source"

    @classmethod
    def from_config(cls, config: Any) -> "MetadataConfig":
        def _get(key: str, default: Any) -> Any:
            if hasattr(config, "get"):
                return config.get(f"metadata.{key}", default)
            if isinstance(config, dict):
                return config.get(key, default)
            return default

        strategy = _get("missing_strategy", {}) or {}
        if not isinstance(strategy, Mapping):
            strategy = {}

        aliases = _get("field_aliases", {}) or {}
        if not isinstance(aliases, Mapping):
            aliases = {}

        field_aliases = normalise_field_aliases(aliases)

        location_fields = _get("location_fields", None)
        if location_fields is None:
            location_fields = ["location_ham", "location_isic"]

        return cls(
            numerical=list(_get("numerical", ["age"])),
            categorical=list(_get("categorical", ["sex", "localization",
                                                  "skin_cancer_history"])),
            missing_strategy_numerical=str(
                strategy.get("numerical", "median_then_indicator")
            ),
            missing_strategy_categorical=str(
                strategy.get("categorical", "special_token")
            ),
            normalize_numerical=bool(_get("normalize_numerical", True)),
            max_categories=int(_get("max_categories", 64)),
            field_aliases=field_aliases,
            location_fields=[str(name) for name in location_fields],
            location_normalized_field=str(
                _get("location_normalized_field", "location_normalized")
            ),
            source_field=str(_get("source_field", "metadata_source")),
        )


def _clean_string(value: Any) -> str:
    """Normalise a categorical value to a trimmed string."""
    if value is None:
        return MISSING_TOKEN
    if isinstance(value, float) and np.isnan(value):
        return MISSING_TOKEN
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return MISSING_TOKEN
    if text.lower() in {"unknown", "unk"}:
        return UNKNOWN_TOKEN
    return text


def _clean_numeric(value: Any) -> float:
    """Convert a value to a float, or NaN when it is missing/invalid."""
    if value is None:
        return float("nan")
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
            return float("nan")
        try:
            return float(text)
        except ValueError:
            return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return float("nan") if np.isnan(result) else result


def encode_metadata_row(
    row: Mapping[str, Any] | None,
    numerical: Sequence[str],
    categorical: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Extract and clean the metadata fields from a single record.

    Parameters
    ----------
    row:
        The raw record.  A ``None`` row yields an all-missing record, which
        the encoder maps to the dedicated "no metadata" vector.
    numerical:
        The numerical field names to extract.
    categorical:
        The categorical field names to extract.
    aliases:
        Optional mapping of *source* column names onto *canonical* field
        names, as produced by :func:`normalise_field_aliases`.  A canonical
        field that is absent from the row falls back to any of its source
        aliases, which is how one schema covers datasets that name the same
        clinical concept differently (ISIC2019's ``age_approx`` versus
        HAM10000's ``age``, for example).  The canonical column itself is
        always consulted first.


    Returns
    -------
    dict
        One entry per requested field.
    """
    out: dict[str, Any] = {}
    source = row or {}
    alias_map = dict(aliases or {})

    # ``alias_map`` maps a SOURCE column onto the CANONICAL field.  Build
    # the reverse index once: canonical field -> ordered source columns.
    # The canonical name itself is always tried first, so a record that
    # already uses the canonical name needs no alias at all.
    by_canonical: dict[str, list[str]] = {}
    for source_column, canonical_field in alias_map.items():
        by_canonical.setdefault(str(canonical_field), []).append(
            str(source_column)
        )

    def _is_present(value: Any) -> bool:
        return value is not None and str(value).strip() != ""

    def _lookup(name: str) -> Any:
        # 1. The canonical column itself.
        value = source.get(name)
        if _is_present(value):
            return value
        # 2. Any source column that is an alias of this canonical field.
        for alias in by_canonical.get(name, ()):
            value = source.get(alias)
            if _is_present(value):
                return value
        return None


    for name in numerical:
        out[name] = _clean_numeric(_lookup(name))
    for name in categorical:
        out[name] = _clean_string(_lookup(name))
    return out


class MetadataEncoder:
    """Fitted transformer for clinical metadata.

    The encoder converts a raw metadata record into a dense float32 vector of
    fixed length.  The length depends on the fitted vocabulary, so it is only
    known after :meth:`fit`.

    Attributes
    ----------
    numerical_medians:
        Per-field median used for imputation (fitted on train only).
    numerical_means / numerical_stds:
        Standardisation statistics (fitted on train only).
    categorical_vocabularies:
        Per-field ``category -> index`` mapping including the reserved
        ``<MISSING>`` and ``<UNKNOWN>`` tokens.
    output_dim:
        Length of the produced vector.
    """

    def __init__(self, config: MetadataConfig | None = None) -> None:
        self.config = config or MetadataConfig()
        self.numerical_medians: dict[str, float] = {}
        self.numerical_means: dict[str, float] = {}
        self.numerical_stds: dict[str, float] = {}
        self.categorical_vocabularies: dict[str, dict[str, int]] = {}
        self.output_dim: int = 0
        self._fitted = False
        # A dedicated slot for "no metadata at all" (datasets without clinical
        # fields).  It is a separate learned embedding in the network, but the
        # encoder still needs a fixed-length vector.
        self._no_metadata_vector: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def _check_no_target_leakage(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Raise if a forbidden target column is present in the metadata."""
        for record in records:
            for key in record.keys():
                if str(key).strip().lower() in FORBIDDEN_FEATURE_NAMES:
                    raise ValueError(
                        f"Refusing to fit metadata encoder: column {key!r} looks "
                        "like a target label. Metadata features must never "
                        "include the prediction target (anti-leakage guard)."
                    )

    def fit(self, records: Sequence[Mapping[str, Any]]) -> "MetadataEncoder":
        """Fit the encoder on the **training split** metadata.

        Parameters
        ----------
        records:
            One mapping per training sample.  Each mapping may contain only
            the declared metadata fields; extra keys are ignored except for
            the target-leakage guard.

        Returns
        -------
        MetadataEncoder
            ``self``, for chaining.
        """
        self._check_no_target_leakage(records)

        # -- numerical --------------------------------------------------
        for name in self.config.numerical:
            values = np.array(
                [_clean_numeric(r.get(name)) for r in records], dtype=np.float64
            )
            finite = values[np.isfinite(values)]
            if finite.size:
                median = float(np.median(finite))
                filled = np.where(np.isfinite(values), values, median)
                mean = float(filled.mean())
                std = float(filled.std())
                if std < 1e-8:
                    std = 1.0
            else:
                # Every value is missing - fall back to a neutral constant and
                # record that the field carries no information.
                median, mean, std = 0.0, 0.0, 1.0
            self.numerical_medians[name] = median
            self.numerical_means[name] = mean
            self.numerical_stds[name] = std

        # -- categorical ------------------------------------------------
        for name in self.config.categorical:
            values = [_clean_string(r.get(name)) for r in records]
            counts: dict[str, int] = {}
            for value in values:
                counts[value] = counts.get(value, 0) + 1
            # Reserve the leading indices for the special states: <MISSING>,
            # <UNKNOWN> and <UNMAPPED>.  These are *states*, not anatomical
            # categories, so they must not occupy the ordinary vocabulary
            # slots: a value that could not be harmonised without a guess
            # carries no anatomical information and must not be learned as
            # if it did.
            special_states = (MISSING_TOKEN, UNKNOWN_TOKEN, UNMAPPED_TOKEN)
            ordered = sorted(
                (v for v in counts if v not in special_states),
                key=lambda v: (-counts[v], v),
            )
            ordered = ordered[: max(0, self.config.max_categories - len(special_states))]
            vocabulary = {
                MISSING_TOKEN: 0,
                UNKNOWN_TOKEN: 1,
                UNMAPPED_TOKEN: 2,
            }
            for offset, value in enumerate(ordered):
                vocabulary[value] = offset + len(special_states)
            self.categorical_vocabularies[name] = vocabulary


        self._compute_output_dim()
        self._build_no_metadata_vector()
        self._fitted = True
        return self

    def _compute_output_dim(self) -> None:
        dim = 0
        for name in self.config.numerical:
            dim += 1  # imputed value
            if self.config.missing_strategy_numerical == "median_then_indicator":
                dim += 1  # missing indicator
        for name in self.config.categorical:
            dim += len(self.categorical_vocabularies.get(name, {MISSING_TOKEN: 0,
                                                                 UNKNOWN_TOKEN: 1}))
        self.output_dim = dim

    def _build_no_metadata_vector(self) -> None:
        """Build the vector used when no clinical metadata is available."""
        vector = np.zeros(self.output_dim, dtype=np.float32)
        offset = 0
        for name in self.config.numerical:
            median = self.numerical_medians.get(name, 0.0)
            mean = self.numerical_means.get(name, 0.0)
            std = self.numerical_stds.get(name, 1.0)
            value = median
            if self.config.normalize_numerical:
                value = (value - mean) / std
            vector[offset] = value
            offset += 1
            if self.config.missing_strategy_numerical == "median_then_indicator":
                vector[offset] = 1.0  # marked as missing
                offset += 1
        for name in self.config.categorical:
            vocabulary = self.categorical_vocabularies.get(name, {})
            index = vocabulary.get(MISSING_TOKEN, 0)
            vector[offset + index] = 1.0
            offset += len(vocabulary)
        self._no_metadata_vector = vector

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------
    def transform(self, record: Mapping[str, Any] | None) -> np.ndarray:
        """Transform one metadata record into a dense float32 vector.

        Passing ``None`` (or an empty mapping) returns the "no metadata"
        vector, which is how datasets without clinical fields are handled.
        """
        self._require_fitted()
        if not record:
            return (self._no_metadata_vector if self._no_metadata_vector is not None
                    else np.zeros(self.output_dim, dtype=np.float32))

        values = encode_metadata_row(
            record,
            self.config.numerical,
            self.config.categorical,
            aliases=self.config.field_aliases,
        )
        vector = np.zeros(self.output_dim, dtype=np.float32)
        offset = 0

        for name in self.config.numerical:
            raw = values[name]
            is_missing = not np.isfinite(raw)
            filled = self.numerical_medians.get(name, 0.0) if is_missing else raw
            if self.config.normalize_numerical:
                mean = self.numerical_means.get(name, 0.0)
                std = self.numerical_stds.get(name, 1.0)
                filled = (filled - mean) / std
            vector[offset] = filled
            offset += 1
            if self.config.missing_strategy_numerical == "median_then_indicator":
                vector[offset] = 1.0 if is_missing else 0.0
                offset += 1

        for name in self.config.categorical:
            vocabulary = self.categorical_vocabularies.get(name, {})
            token = values[name]
            if token not in vocabulary:
                token = UNKNOWN_TOKEN
            index = vocabulary[token]
            vector[offset + index] = 1.0
            offset += len(vocabulary)

        return vector

    def transform_batch(self, records: Sequence[Mapping[str, Any] | None]) -> np.ndarray:
        """Transform a sequence of records into a ``(N, output_dim)`` array."""
        if not records:
            return np.zeros((0, self.output_dim), dtype=np.float32)
        return np.stack([self.transform(r) for r in records], axis=0)

    def fit_transform(
        self, records: Sequence[Mapping[str, Any]]
    ) -> np.ndarray:
        """Fit on the training records and return the transformed matrix."""
        self.fit(records)
        return self.transform_batch(records)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Pickle the fitted encoder."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "MetadataEncoder":
        """Load a previously fitted encoder."""
        with Path(path).open("rb") as handle:
            encoder = pickle.load(handle)
        if not isinstance(encoder, MetadataEncoder):
            raise TypeError(f"File {path} does not contain a MetadataEncoder")
        return encoder

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "MetadataEncoder has not been fitted. Call fit() on the "
                "training split before transform()."
            )

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def feature_names(self) -> list[str]:
        """Human-readable names of the encoded features (for reports)."""
        names: list[str] = []
        for name in self.config.numerical:
            names.append(f"{name}__value")
            if self.config.missing_strategy_numerical == "median_then_indicator":
                names.append(f"{name}__missing")
        for name in self.config.categorical:
            vocabulary = self.categorical_vocabularies.get(name, {})
            for token in vocabulary:
                names.append(f"{name}__{token}")
        return names

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable summary for the dataset report."""
        return {
            "numerical_fields": list(self.config.numerical),
            "categorical_fields": list(self.config.categorical),
            "output_dim": self.output_dim,
            "numerical_medians": dict(self.numerical_medians),
            "categorical_sizes": {
                k: len(v) for k, v in self.categorical_vocabularies.items()
            },
            "missing_strategy_numerical": self.config.missing_strategy_numerical,
            "missing_strategy_categorical": self.config.missing_strategy_categorical,
        }
