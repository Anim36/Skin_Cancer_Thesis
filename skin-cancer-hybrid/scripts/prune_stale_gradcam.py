"""Delete the Grad-CAM figures that the index does not reference.

The stale files are leftovers from the intermediate iterations of the
generation script during this session (they sit in the flat
``correct/`` layout and in the old class sub-folders).  They are not part
of the deliverable and would confuse the thesis figure set.

Only files that
  * live under the Grad-CAM output directory,
  * are PNG files, and
  * are NOT referenced by ``index.json``
are removed.  Nothing outside the directory is touched, and the indexed
figures are never deleted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

GRADCAM = ROOT / "reports" / "gradcam_examples" / "hybrid_20261114-103420"


def main() -> int:
    index = json.loads((GRADCAM / "index.json").read_text(encoding="utf-8"))
    referenced = {(ROOT / e["figure"]).resolve() for e in index["examples"]}

    stale = [
        path
        for path in sorted(GRADCAM.rglob("*.png"))
        if path.resolve() not in referenced
    ]

    print(f"  referenced by the index : {len(referenced)}")
    print(f"  stale figures to remove : {len(stale)}")

    for path in stale:
        path.unlink()
        print(f"    removed {path.relative_to(GRADCAM)}")

    # Remove the now-empty directories, keeping the root.
    for directory in sorted(
        (p for p in GRADCAM.rglob("*") if p.is_dir()),
        key=lambda p: -len(p.parts),
    ):
        try:
            directory.rmdir()
        except OSError:
            pass  # not empty, keep it

    remaining = sorted(GRADCAM.rglob("*.png"))
    print()
    print(f"  figures remaining: {len(remaining)}")
    for path in remaining:
        print(f"    {path.relative_to(GRADCAM)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
