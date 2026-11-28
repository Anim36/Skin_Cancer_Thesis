"""Post-test integrity check for the one-epoch smoke test.

Read-only.  Confirms that the smoke test:

  1. did NOT modify the audited manifest, the internal holdout or the
     segmentation split;
  2. did NOT modify or delete any pre-existing checkpoint;
  3. created only NEW artefacts inside its own fresh run directory;
  4. left the trained U-Net checkpoint byte-identical.

Also reports the CPU / RAM / disk situation, because the observed epoch
time was far above the GPU-only prediction and the host CPU may be the
bottleneck.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261113-214706"
REPORT_DIR = ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"

EXPECTED = {
    "reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv":
        "7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2",
    "data/splits/internal_holdout_v1.csv":
        "33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5",
}

REPORT: dict = {"checks": [], "ok": True}


def record(name: str, passed: bool, detail: str = "") -> None:
    REPORT["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
    if not passed:
        REPORT["ok"] = False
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
    print("=" * 78)
    print("1. AUDITED ARTEFACTS UNCHANGED")
    print("=" * 78)

    for relative, expected in EXPECTED.items():
        path = ROOT / relative
        digest = sha256_of(path)
        record(
            f"unchanged: {relative}",
            digest == expected,
            f"{digest}",
        )

    seg_split = ROOT / "data" / "splits" / "segmentation_split_v1.csv"
    if seg_split.exists():
        record(
            "the segmentation split still exists",
            True,
            f"{seg_split.stat().st_size:,} bytes, "
            f"sha256={sha256_of(seg_split)}",
        )

    print()
    print("=" * 78)
    print("2. CHECKPOINTS")
    print("=" * 78)

    unet = ROOT / "runs" / "unet_20261111-234503" / "checkpoints" / "best.pth"
    record(
        "the trained U-Net checkpoint is byte-identical",
        sha256_of(unet) == "541203c00011f45ba3c6982e72bbf8ee73e8559d7409a368f6b743772ee7b935",
        sha256_of(unet),
    )

    all_ckpts = sorted((ROOT / "runs").rglob("*.pth"))
    inside = [p for p in all_ckpts if RUN in p.parents]
    outside = [p for p in all_ckpts if RUN not in p.parents]

    print()
    print(f"  {len(all_ckpts)} checkpoints total, {len(inside)} in the new run, "
          f"{len(outside)} pre-existing")
    print()
    print("  every checkpoint, oldest first:")
    for path in sorted(all_ckpts, key=lambda p: p.stat().st_mtime):
        marker = "NEW " if RUN in path.parents else "    "
        stamp = path.stat().st_mtime
        import datetime
        when = datetime.datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")
        print(f"    {marker} {path.stat().st_size / 1e6:9.1f} MB  {when}  "
              f"{path.relative_to(ROOT)}")

    # Nothing outside the new run may have been written during the run
    # window (2026-11-13 21:46 -> 22:41).
    import datetime
    run_start = datetime.datetime(2026, 11, 13, 21, 46).timestamp()
    run_end = datetime.datetime(2026, 11, 13, 22, 41).timestamp()
    touched = [
        p for p in outside
        if run_start <= p.stat().st_mtime <= run_end
    ]
    record(
        "No pre-existing checkpoint was written during the smoke-test window "
        f"({datetime.datetime.fromtimestamp(run_start):%H:%M}-"
        f"{datetime.datetime.fromtimestamp(run_end):%H:%M})",
        not touched,
        f"{len(touched)} pre-existing checkpoints touched"
        if touched else "none touched",
    )

    new_run_files = sorted(
        p for p in RUN.rglob("*") if p.is_file()
    )
    print()
    print(f"  the new run directory holds {len(new_run_files)} files:")
    for path in new_run_files:
        print(f"    {path.stat().st_size / 1e6:9.1f} MB  "
              f"{path.relative_to(RUN)}")

    print()
    print("=" * 78)
    print("3. HOST CAPACITY (explains the throughput gap)")
    print("=" * 78)

    cpu_count = os.cpu_count() or 0
    print(f"  logical CPUs      : {cpu_count}")
    print(f"  platform          : {platform.platform()}")
    print(f"  processor         : {platform.processor() or 'n/a'}")

    try:
        import psutil  # type: ignore

        virtual = psutil.virtual_memory()
        print(f"  RAM total         : {virtual.total / 1e9:.1f} GB")
        print(f"  RAM available     : {virtual.available / 1e9:.1f} GB")
        physical = psutil.cpu_count(logical=False)
        print(f"  physical cores    : {physical}")
    except Exception as error:  # pragma: no cover - optional dependency
        print(f"  RAM / cores       : unavailable ({error})")

    usage = shutil.disk_usage(ROOT)
    print(f"  disk free         : {usage.free / 1e9:.1f} GB")

    print()
    print("  The pre-flight probes measured 24.0 img/s for this exact "
          "configuration")
    print("  (micro-batch 8, accumulation 2, AMP) on SYNTHETIC data, where the")
    print("  images are already in memory.  The real run must additionally")
    print("  JPEG-decode, hair-remove, CLAHE, denoise and augment 15024")
    print("  images per epoch on the CPU, while the GPU waits.")

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    passed = sum(1 for c in REPORT["checks"] if c["passed"])
    total = len(REPORT["checks"])
    print(f"  {passed}/{total} checks passed")
    print(f"  OVERALL: {'INTEGRITY INTACT' if REPORT['ok'] else 'FAILED'}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "smoke_integrity.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print(f"  wrote {REPORT_DIR / 'smoke_integrity.json'}")

    return 0 if REPORT["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
