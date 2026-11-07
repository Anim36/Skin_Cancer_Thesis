"""Shared paths for the relocated audit scripts.

The audit scripts used to live loose in ``f:\\Thesis\\`` and referred to their
inputs and their outputs by absolute path.  They now live in ``scripts/audit/``
inside the repository, so every path is resolved from this file's own location
instead.

Three locations matter:

``EVIDENCE_DIR``
    ``reports/audit_evidence/`` - tracked by git.  Holds the human visual
    ground truth, which is the one artefact in this audit that no machine can
    regenerate: it is the result of a person looking at side-by-side
    renderings.  It is never edited.

``WORK_DIR``
    ``reports/audit_evidence/work/`` - not tracked by git.  Holds the
    intermediate artefacts of earlier audit stages and the results the scripts
    write.  Everything in it is reproducible by re-running the stage that
    produced it.

``OUTPUT_DIR``
    ``reports/audit_evidence/work/outputs/`` - not tracked by git.  Where the
    relocated scripts write their results.
"""

from __future__ import annotations

from pathlib import Path

#: The project root, i.e. the ``skin-cancer-hybrid`` directory.
ROOT = Path(__file__).resolve().parents[2]

#: Where the dataset manifests and inspection tables live.
BASE = ROOT / "reports" / "dataset_inspection"

#: Tracked audit evidence that ships with the repository.
EVIDENCE_DIR = ROOT / "reports" / "audit_evidence"

#: The human visual ground truth: 79 pairs labelled by eye, DUPLICATE or
#: DIFFERENT.  Irreplaceable - copied in verbatim, never edited.
GROUND_TRUTH = EVIDENCE_DIR / "human_visual_ground_truth.json"

#: Untracked working area for intermediate artefacts and script results.
WORK_DIR = EVIDENCE_DIR / "work"

#: Where the relocated audit scripts write their results.
OUTPUT_DIR = WORK_DIR / "outputs"


def evidence_path(name: str) -> Path:
    """Return the path of an audit artefact, checking that it is present.

    Intermediate artefacts are reproducible but are deliberately not tracked by
    git, so they are looked up in the working area first and then in the
    tracked evidence directory.  A missing file raises with the name of the
    script that produces it rather than a bare ``FileNotFoundError``.
    """
    for candidate in (WORK_DIR / name, EVIDENCE_DIR / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{name} is not available. It is an intermediate audit artefact, so it "
        f"is not tracked by git. Regenerate it with the audit script that "
        f"produces it, or copy it into {WORK_DIR}."
    )


def output_path(name: str) -> Path:
    """Return the path a script result is written to, creating the directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / name
