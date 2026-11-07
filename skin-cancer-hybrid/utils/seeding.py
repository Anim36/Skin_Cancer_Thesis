"""Reproducible seeding and deterministic execution helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

__all__ = ["seed_everything", "worker_init_fn", "seed_worker", "get_generator"]


def seed_everything(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch RNGs.

    Parameters
    ----------
    seed:
        The base random seed.
    deterministic:
        When true, cuDNN is put into deterministic mode and benchmarking is
        disabled.  This trades a small amount of throughput for reproducibility
        across runs of the same experiment.

    Returns
    -------
    int
        The seed that was applied, for convenient logging.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return seed

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.backends.cudnn.benchmark = True

    return seed


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker so each worker has a distinct, reproducible RNG.

    PyTorch calls this automatically when it is passed as ``worker_init_fn``.
    Without it, every worker inherits the parent's RNG state and produces
    identical augmentation sequences.
    """
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    # Each worker inherits the parent's OpenCV thread pool.  With several
    # workers on a machine with many cores this oversubscribes the CPU and
    # stalls the loader, so the pool is limited to one thread per worker -
    # decoding a single image does not benefit from more.
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:  # pragma: no cover - OpenCV is optional at this point
        pass


#: Alias kept for readability at call sites.
worker_init_fn = seed_worker


def get_generator(seed: int) -> Any:
    """Return a seeded ``torch.Generator`` for DataLoader shuffling."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def capture_generator_state(generator: Any) -> dict[str, Any] | None:
    """Capture the state of a ``torch.Generator`` so it can be restored.

    A DataLoader's shuffle order is drawn from its ``generator``.  That
    generator's state therefore advances once per epoch, and it is part of the
    training trajectory.  Restoring the torch, NumPy and Python RNG states is
    not enough to reproduce a run: the loader would replay its permutations
    from the beginning and train on a different sample order.

    Parameters
    ----------
    generator:
        The ``torch.Generator`` used by the DataLoader, or ``None``.

    Returns
    -------
    dict or None
        A serialisable state dictionary, or ``None`` when there is no
        generator to capture.
    """
    if generator is None:
        return None
    try:
        state = generator.get_state()
    except AttributeError:
        # Not a torch.Generator - nothing portable to capture.
        return None
    return {"cpu_rng_state": state}


def restore_generator_state(
    generator: Any, state: Mapping[str, Any] | None
) -> bool:
    """Restore a state captured by :func:`capture_generator_state`.

    Returns
    -------
    bool
        ``True`` when the state was restored, ``False`` when there was no
        state to restore.  The caller uses the return value to decide
        whether a checkpoint is complete enough to reproduce a run.
    """
    if generator is None or not state:
        return False
    cpu_state = state.get("cpu_rng_state")
    if cpu_state is None:
        return False
    try:
        generator.set_state(cpu_state)
    except (RuntimeError, TypeError, ValueError):
        return False
    return True
