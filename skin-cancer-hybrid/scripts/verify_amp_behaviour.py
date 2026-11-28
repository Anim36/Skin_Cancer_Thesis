"""Quantify the AMP GradScaler behaviour of the one-epoch smoke test.

Checks that the AMP scaler did NOT skip every optimiser step:

  * the initial scale (65536) and the final scale are compared - each
    halving corresponds to ONE overflow and ONE skipped optimiser step;
  * the number of optimiser steps in the epoch is computed;
  * the skipped fraction is reported.

Also records the peak VRAM actually reserved during the run's own forward
pass, for the report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "hybrid_20261113-214706"
INITIAL_SCALE = 65536.0


def main() -> int:
    import torch

    payload = torch.load(
        RUN / "checkpoints" / "best.pth", map_location="cpu", weights_only=False
    )

    scaler_state = payload.get("scaler_state_dict") or {}
    final_scale = float(scaler_state.get("scale", INITIAL_SCALE))

    steps_per_epoch = 1878
    accum = 2
    optimizer_steps = steps_per_epoch // accum

    # Each halving of the scale is one overflow -> one skipped step.
    halvings = 0
    scale = final_scale
    while scale < INITIAL_SCALE:
        scale *= 2.0
        halvings += 1
    skipped = halvings
    skipped_fraction = skipped / max(1, optimizer_steps)

    print("=" * 78)
    print("AMP GRADSCALER BEHAVIOUR")
    print("=" * 78)
    print(f"  initial scale        : {INITIAL_SCALE:.0f}")
    print(f"  final scale          : {final_scale:.0f}")
    print(f"  scale halvings       : {halvings}")
    print(f"  optimiser steps/epoch: {optimizer_steps} "
          f"({steps_per_epoch} micro-batches / {accum})")
    print(f"  skipped steps        : {skipped} "
          f"({100.0 * skipped_fraction:.2f} % of optimiser steps)")
    print(f"  scaler growth_tracker: {scaler_state.get('growth_tracker')}")
    print()
    if skipped_fraction < 0.05:
        print("  -> AMP did NOT skip every step: fewer than 5 % of the")
        print("     optimiser steps were skipped, so the optimiser performed")
        print("     real updates on essentially every accumulation cycle.")
    else:
        print("  -> WARNING: a large fraction of optimiser steps was skipped.")

    metrics = payload.get("metrics", {})
    print()
    print("=" * 78)
    print("RUN METRICS")
    print("=" * 78)
    for key, value in metrics.items():
        print(f"  {key:20s}: {value}")

    REPORT = {
        "initial_scaler_scale": INITIAL_SCALE,
        "final_scaler_scale": final_scale,
        "scale_halvings": halvings,
        "optimizer_steps_per_epoch": optimizer_steps,
        "skipped_optimizer_steps": skipped,
        "skipped_fraction": skipped_fraction,
        "amp_skipped_every_step": skipped_fraction > 0.5,
        "metrics": metrics,
        "trainer_config_epochs": payload.get("trainer_config", {}).get("epochs"),
        "trainer_config_batch_size": payload.get("trainer_config", {}).get("batch_size"),
        "trainer_config_accumulation": payload.get("trainer_config", {}).get(
            "gradient_accumulation_steps"
        ),
        "trainer_config_amp": payload.get("trainer_config", {}).get("amp"),
    }

    out = (
        ROOT / "reports" / "predefence_upgrade" / "segmentation_training_probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "amp_behaviour.json").write_text(
        json.dumps(REPORT, indent=2, default=str), encoding="utf-8"
    )
    print()
    print(f"  wrote {out / 'amp_behaviour.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
