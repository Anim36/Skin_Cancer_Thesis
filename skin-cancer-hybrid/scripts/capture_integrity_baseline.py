"""Capture the integrity baseline for the final evaluation.

Records the SHA-256 of every artefact that must not change during the
evaluation and the Grad-CAM generation:

  * the audited master manifest,
  * the internal holdout file,
  * the U-Net train/validation split,
  * every checkpoint in ``runs/``.

The baseline is written to ``reports/final_evaluation/integrity_baseline.json``
and re-verified at the end of the whole procedure.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

BASELINE_PATH = (
    ROOT / "reports" / "final_evaluation" / "integrity_baseline.json"
)

TRACKED_FILES = [
    "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv",
    "data/splits/internal_holdout_v1.csv",
    "data/splits/segmentation_split_v1.csv",
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect() -> dict:
    files: dict[str, dict] = {}

    for relative in TRACKED_FILES:
        path = ROOT / relative
        if path.exists():
            files[relative] = {
                "sha256": sha256_of(path),
                "size": path.stat().st_size,
            }
        else:
            files[relative] = {"sha256": None, "size": None, "missing": True}

    checkpoints: dict[str, dict] = {}
    for path in sorted((ROOT / "runs").rglob("*.pth")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        checkpoints[key] = {
            "sha256": sha256_of(path),
            "size": path.stat().st_size,
        }

    for path in sorted((ROOT / "runs").rglob("*.pkl")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        checkpoints[key] = {
            "sha256": sha256_of(path),
            "size": path.stat().st_size,
        }

    return {
        "files": files,
        "checkpoints": checkpoints,
        "num_checkpoints": len(checkpoints),
    }


def main() -> int:
    baseline = collect()

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(baseline, indent=2, default=str), encoding="utf-8"
    )

    print("=" * 78)
    print("INTEGRITY BASELINE")
    print("=" * 78)
    for relative, info in baseline["files"].items():
        state = "MISSING" if info.get("missing") else info["sha256"]
        print(f"  {relative}")
        print(f"    {state}")

    print()
    print(f"  checkpoints tracked: {baseline['num_checkpoints']}")
    for key, info in baseline["checkpoints"].items():
        print(f"    {key}")
        print(f"      {info['sha256']}  ({info['size']:,} bytes)")

    print()
    print(f"  wrote {BASELINE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
