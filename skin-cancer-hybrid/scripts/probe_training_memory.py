"""Phase B: short training-memory feasibility probe for the U-Net segmenter.

Purpose
=======
Answer one question with evidence: **does the approved U-Net training
configuration fit in the 8 GiB of a GTX 1070?**

This is a *memory probe*, not training.

What it does
============
For each requested batch size it:

1. builds a **fresh temporary** U-Net with the approved geometry;
2. builds a **fresh temporary** AdamW optimiser with the approved
   hyper-parameters;
3. takes one **real** batch from the approved segmentation split - the
   *training* partition only, never the holdout and never the classification
   test set;
4. runs **one** forward pass, **one** backward pass and **one** optimiser
   step;
5. records the peak allocated and reserved VRAM, the latency and any CUDA
   error;
6. deletes the model, the optimiser, the tensors and the batch, and empties
   the CUDA cache.

What it deliberately does **not** do
====================================
* It does **not** run an epoch, a training loop or a schedule.
* It does **not** write a checkpoint, and it does **not** load one.
* It does **not** read the reserved internal holdout or the classification
  test split.
* It does **not** touch the audited manifest, the split artifact or any
  existing checkpoint.
* It does **not** enable AMP: the approved configuration is FP32.
* The single optimiser step is a *memory probe*.  The resulting weights are
  discarded and are never interpreted as training.

Safety
======
The probe stops at the first configuration that either raises an OOM or
exceeds the safety threshold, and it never retries a configuration that
failed.  Every batch size is measured in its **own** subprocess, so a
configuration that corrupts the CUDA context cannot affect the others.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_OUT = Path(r"F:\Thesis\_p2_probe_results")
WORKER = Path(__file__).with_name("_probe_training_memory_worker.py")

#: Fraction of the total VRAM above which a configuration is considered
#: unsafe and the probe stops.
SAFETY_FRACTION = 0.85


def nvidia_smi_snapshot() -> dict:
    """Read the GPU state through nvidia-smi."""
    query = (
        "name,memory.total,memory.used,memory.free,utilization.gpu,"
        "temperature.gpu,driver_version"
    )
    try:
        raw = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    fields = [value.strip() for value in raw.split(",")]
    if len(fields) < 7:
        return {"error": f"unexpected nvidia-smi output: {raw!r}"}
    return {
        "name": fields[0],
        "memory_total_mib": int(fields[1]),
        "memory_used_mib": int(fields[2]),
        "memory_free_mib": int(fields[3]),
        "utilization_percent": int(fields[4]),
        "temperature_c": int(fields[5]),
        "driver_version": fields[6],
    }


class _GpuSampler:
    """Samples the GPU state in the background while a configuration runs.

    ``torch.cuda.max_memory_allocated`` reports what the PyTorch caching
    allocator held.  ``nvidia-smi`` reports what the *driver* saw, which
    includes the CUDA context itself and any caching the driver does on its
    own.  Both are recorded, because only the driver number bounds the
    physical card.
    """

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = False
        self._thread = None

    def _run(self) -> None:
        while not self._stop:
            snapshot = nvidia_smi_snapshot()
            if "error" not in snapshot:
                self.samples.append(
                    {
                        "memory_used_mib": snapshot["memory_used_mib"],
                        "memory_free_mib": snapshot["memory_free_mib"],
                        "utilization_percent": snapshot["utilization_percent"],
                    }
                )
            time.sleep(self.interval)

    def start(self) -> None:
        import threading

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=10)

    def peak(self) -> dict:
        if not self.samples:
            return {}
        return {
            "max_memory_used_mib": max(
                sample["memory_used_mib"] for sample in self.samples
            ),
            "min_memory_free_mib": min(
                sample["memory_free_mib"] for sample in self.samples
            ),
            "max_utilization_percent": max(
                sample["utilization_percent"] for sample in self.samples
            ),
            "n_samples": len(self.samples),
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Short training-memory feasibility probe for the U-Net."
    )
    parser.add_argument(
        "--batch-sizes", default="1,2,4",
        help="Comma-separated batch sizes to probe, in ascending order.",
    )
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_OUT),
        help="Where the per-configuration results are written.",
    )
    parser.add_argument(
        "--config", default="configs/default.yaml",
        help="The base configuration the probe reads the approved values from.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_sizes = [
        int(value) for value in args.batch_sizes.split(",") if value.strip()
    ]

    baseline = nvidia_smi_snapshot()
    total_mib = baseline.get("memory_total_mib", 8192)
    safety_mib = int(total_mib * SAFETY_FRACTION)

    print("=" * 78)
    print("PHASE B - U-NET TRAINING MEMORY FEASIBILITY PROBE")
    print("=" * 78)
    print(f"  GPU                 : {baseline.get('name')}")
    print(f"  total VRAM          : {total_mib} MiB")
    print(f"  background usage    : {baseline.get('memory_used_mib')} MiB")
    print(f"  safety threshold    : {safety_mib} MiB "
          f"({int(SAFETY_FRACTION * 100)} % of total)")
    print(f"  batch sizes to probe: {batch_sizes}")
    print(f"  precision           : FP32 (AMP is not enabled)")
    print()

    results: list[dict] = []
    stopped_early = False
    stop_reason = ""

    for batch_size in batch_sizes:
        if stopped_early:
            results.append(
                {
                    "batch_size": batch_size,
                    "status": "not_attempted",
                    "reason": f"the probe stopped earlier: {stop_reason}",
                }
            )
            continue

        print(f"  -> probing batch size {batch_size} ...", flush=True)
        result_file = out_dir / f"batch_{batch_size}.json"

        # Each configuration runs in its own process: a configuration that
        # corrupts the CUDA context must not affect the others.
        command = [
            sys.executable,
            str(WORKER),
            "--batch-size", str(batch_size),
            "--config", args.config,
            "--result-file", str(result_file),
        ]

        # The GPU state is sampled while the configuration runs, so that the
        # *process* memory is captured and not only the PyTorch allocator's
        # view of it.
        sampler = _GpuSampler()
        sampler.start()
        started = time.perf_counter()
        try:
            process = subprocess.run(
                command, capture_output=True, text=True, cwd=str(REPO), timeout=1800
            )
        finally:
            sampler.stop()
        wall_seconds = time.perf_counter() - started

        payload: dict = {}
        if result_file.exists():
            payload = json.loads(result_file.read_text(encoding="utf-8"))

        entry = {
            "batch_size": batch_size,
            "status": payload.get("status", "unknown"),
            "wall_seconds": round(wall_seconds, 2),
            "returncode": process.returncode,
            "nvidia_smi_during_run": sampler.samples,
            "nvidia_smi_peak_during_run": sampler.peak(),
            **payload,
        }
        results.append(entry)

        if entry.get("status") == "ok":
            print(
                f"     peak allocated {entry.get('peak_allocated_mib')} MiB, "
                f"reserved {entry.get('peak_reserved_mib')} MiB, "
                f"fwd {entry.get('forward_ms')} ms, "
                f"bwd {entry.get('backward_ms')} ms, "
                f"step {entry.get('optimizer_step_ms')} ms"
            )
        else:
            print(f"     FAILED: {entry.get('error')}")

        # -- safety gate --------------------------------------------------
        peak = entry.get("peak_reserved_mib")
        if entry.get("status") == "oom" or entry.get("cuda_oom"):
            stopped_early = True
            stop_reason = (
                f"batch size {batch_size} raised a CUDA out-of-memory error"
            )
        elif isinstance(peak, (int, float)) and peak > safety_mib:
            stopped_early = True
            stop_reason = (
                f"batch size {batch_size} reserved {peak} MiB, which exceeds "
                f"the {safety_mib} MiB safety threshold"
            )
        elif process.returncode != 0 and entry.get("status") != "ok":
            stopped_early = True
            stop_reason = (
                f"batch size {batch_size} failed with exit code "
                f"{process.returncode}"
            )

        if stopped_early:
            print()
            print(f"  STOPPING: {stop_reason}")
            print("  No further configuration is attempted.")
            break

    summary = {
        "probe": "Phase B - U-Net training memory feasibility",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": baseline,
        "safety_fraction": SAFETY_FRACTION,
        "safety_threshold_mib": safety_mib,
        "precision": "fp32",
        "amp_enabled": False,
        "batch_sizes_requested": batch_sizes,
        "results": results,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "final_gpu_state": nvidia_smi_snapshot(),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for entry in results:
        print(
            f"  bs={entry['batch_size']:<3} {entry.get('status', '?'):<14} "
            f"alloc={entry.get('peak_allocated_mib')} MiB  "
            f"reserved={entry.get('peak_reserved_mib')} MiB  "
            f"fwd={entry.get('forward_ms')} ms  "
            f"bwd={entry.get('backward_ms')} ms  "
            f"step={entry.get('optimizer_step_ms')} ms"
        )
    print()
    print(f"  summary : {summary_path}")
    print(f"  final GPU: {summary['final_gpu_state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
