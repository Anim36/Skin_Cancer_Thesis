"""Verify the integrity of every protected artefact after the evaluation.

Re-reads the baseline that was captured *before* the evaluation started and
compares it with the current state.  The baseline lives at
``reports/final_evaluation/integrity_baseline.json``.

Checks
------
* the audited master manifest is byte-identical,
* the internal holdout file is byte-identical,
* the U-Net train/validation split is byte-identical,
* every checkpoint under ``runs/`` is byte-identical - the classifier
  best/last checkpoints, the U-Net checkpoint and every pre-existing
  experiment checkpoint,
* no checkpoint was added or removed.

Also records the SHA-256 of the trained U-Net checkpoint and of the two
classifier checkpoints in the final report.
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
OUT = ROOT / "reports" / "final_evaluation" / "hybrid_20261114-103420"

REPORT: dict = {"checks": [], "ok": True}


def record(name: str, passed: bool, detail: str = "") -> None:
    if not passed:
        REPORT["ok"] = False
    REPORT["checks"].append(
        {"name": name, "passed": bool(passed), "detail": detail}
    )
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    print("=" * 78)
    print("1. AUDITED MANIFEST, INTERNAL HOLDOUT AND SPLITS")
    print("=" * 78)

    for relative, info in baseline["files"].items():
        path = ROOT / relative
        if info.get("missing"):
            record(f"unchanged: {relative}", not path.exists(), "still absent")
            continue
        digest = sha256_of(path)
        record(
            f"unchanged: {relative}",
            digest == info["sha256"],
            digest,
        )

    print()
    print("=" * 78)
    print("2. CHECKPOINTS")
    print("=" * 78)

    recorded = baseline["checkpoints"]
    current = {}
    for path in sorted((ROOT / "runs").rglob("*.pth")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        current[key] = sha256_of(path)
    for path in sorted((ROOT / "runs").rglob("*.pkl")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        current[key] = sha256_of(path)

    changed = []
    for key, info in recorded.items():
        if key not in current:
            changed.append(f"{key} (MISSING)")
            continue
        if current[key] != info["sha256"]:
            changed.append(key)

    record(
        "every checkpoint is byte-identical to the baseline",
        not changed,
        f"{len(recorded)} checkpoint(s) checked"
        if not changed
        else f"changed: {changed}",
    )

    added = sorted(set(current) - set(recorded))
    record(
        "no checkpoint was added",
        not added,
        "none added" if not added else f"added: {added}",
    )

    # -- the specific artefacts the thesis names ------------------------
    print()
    print("  the specific checkpoints the thesis names:")
    named = [
        "runs/hybrid_20261114-103420/checkpoints/best.pth",
        "runs/hybrid_20261114-103420/checkpoints/last.pth",
        "runs/hybrid_20261114-103420/checkpoints/metadata_encoder.pkl",
        "runs/unet_20261111-234503/checkpoints/best.pth",
        "runs/unet_20261111-234503/checkpoints/last.pth",
    ]
    for relative in named:
        path = ROOT / relative
        key = relative
        if not path.exists():
            record(f"unchanged: {relative}", False, "MISSING")
            continue
        digest = sha256_of(path)
        expected = recorded.get(key, {}).get("sha256")
        record(
            f"unchanged: {relative}",
            digest == expected,
            digest,
        )

    print()
    print("=" * 78)
    print("3. THE TEST PARTITION WAS NOT MODIFIED")
    print("=" * 78)

    manifest = ROOT / "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv"
    import pandas as pd

    frame = pd.read_csv(manifest)
    counts = frame["split"].astype(str).str.strip().value_counts().to_dict()
    print(f"  split sizes: {counts}")

    # The manifest labels the validation partition "validation".
    validation_rows = counts.get("validation", counts.get("val", 0))

    record(
        "the test partition still holds 3118 rows",
        counts.get("test") == 3118,
        f"test={counts.get('test')}",
    )
    record(
        "the train/val/test sizes still match the training run",
        counts.get("train") == 15024 and validation_rows == 3077,
        f"train={counts.get('train')} val={validation_rows}",
    )

    print()
    print("=" * 78)
    print("4. NO CREDENTIAL FILE WAS TOUCHED")
    print("=" * 78)

    env_files = sorted(ROOT.glob(".env*"))
    record(
        "no .env file exists in the project",
        not env_files,
        f"{len(env_files)} found" if env_files else "none",
    )

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    passed = sum(1 for c in REPORT["checks"] if c["passed"])
    total = len(REPORT["checks"])
    print(f"  {passed}/{total} checks passed")
    print(f"  OVERALL: {'INTEGRITY INTACT' if REPORT['ok'] else 'INTEGRITY VIOLATED'}")

    # -- the SHA-256 values the final report cites ----------------------
    digests = {}
    for relative in named:
        path = ROOT / relative
        if path.exists():
            digests[relative] = sha256_of(path)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "integrity_verification.json").write_text(
        json.dumps(
            {
                "report": REPORT,
                "digests": digests,
                "baseline": str(BASELINE_PATH),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {OUT / 'integrity_verification.json'}")

    return 0 if REPORT["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
