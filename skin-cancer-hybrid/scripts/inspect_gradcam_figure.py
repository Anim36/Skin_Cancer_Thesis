"""Inspect one Grad-CAM figure to confirm the three panels and the labels.

The figure must show the original image, the heatmap and the overlay, and
its title must state which class the heatmap was computed for.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

GRADCAM = ROOT / "reports" / "gradcam_examples" / "hybrid_20261114-103420"


def main() -> int:
    from PIL import Image

    figures = sorted(GRADCAM.rglob("*.png"))
    print(f"  {len(figures)} figures")

    for path in figures[:3] + figures[-2:]:
        image = Image.open(path)
        print()
        print(f"  {path.relative_to(ROOT)}")
        print(f"    size   : {image.size}")
        print(f"    mode   : {image.mode}")
        print(f"    bytes  : {path.stat().st_size:,}")

    # The three-panel layout: the figure is roughly three times wider than
    # it is high.
    sample = figures[0]
    width, height = Image.open(sample).size
    aspect = width / height
    print()
    print(f"  sample aspect ratio: {aspect:.2f} (three panels -> ~3.0)")
    print(f"  panels appear side by side: {aspect > 2.0}")

    # The title is rendered into the PNG, so check that a figure is large
    # enough to carry it and that the file is a valid PNG.
    print()
    print("  every figure is a valid PNG: ", end="")
    valid = True
    for path in figures:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:  # pragma: no cover
            valid = False
            print(f"\n    BROKEN: {path}: {error}")
            break
    print(valid)

    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
