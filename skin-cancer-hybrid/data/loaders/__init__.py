"""Dataset loaders, harmonisation and the manifest pipeline."""

from data.dataset_names import normalise_dataset_name
from data.loaders.base import (
    BaseDatasetLoader,
    DatasetManifest,
    SampleRecord,
)
from data.loaders.ham10000 import HAM10000Loader
from data.loaders.isic2018 import ISIC2018Loader
from data.loaders.isic2019 import ISIC2019Loader
from data.loaders.pad_ufes20 import PADUFES20Loader

#: Registry mapping the dataset name to its loader class.
LOADERS = {
    "ham10000": HAM10000Loader,
    "isic2018": ISIC2018Loader,
    "isic2019": ISIC2019Loader,
    "pad_ufes20": PADUFES20Loader,
}

def resolve_loader_class(name: str) -> type[BaseDatasetLoader]:
    """Return the loader class for a dataset name, regardless of its case.

    The registry is keyed by the canonical, lower-case identifier, but the
    audited manifest spells its datasets in upper case (``HAM10000``,
    ``ISIC2019``).  Resolving through
    :func:`data.dataset_names.normalise_dataset_name` means a caller never
    has to know which spelling a given source uses.

    An unknown name raises :class:`KeyError`: it is reported, never guessed.
    """
    canonical = normalise_dataset_name(name)
    if canonical is None:
        raise KeyError(
            f"Unknown dataset name {name!r}; expected one of {sorted(LOADERS)}."
        )
    return LOADERS[canonical]


__all__ = [
    "BaseDatasetLoader",
    "DatasetManifest",
    "SampleRecord",
    "HAM10000Loader",
    "ISIC2018Loader",
    "ISIC2019Loader",
    "PADUFES20Loader",
    "LOADERS",
    "resolve_loader_class",
]
