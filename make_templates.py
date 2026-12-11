"""Build digit templates from example PiCUS images whose labels were typed in by hand.

Usage:  python make_templates.py templates/examples.json
The JSON lists images and the numbers printed on them (scale labels left to right,
x-axis labels left to right, y-axis labels top to bottom). Only the image is read.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tomoreverse.layout import find_colourbar, grey_axis_lines
from tomoreverse.ocr import group_glyphs, glyph_vector
from tomoreverse.scales import _clear_y_ticks

HERE = Path(__file__).resolve().parent


def regions(im):
    bar = find_colourbar(im)
    rows, cols = grey_axis_lines(im)
    ay, ax = rows[0], cols[0]
    return {"scale": im[bar[1] + 2: bar[1] + 15],
            "x": im[ay + 3: ay + 18, ax + 2:],
            "y": _clear_y_ticks(im[: ay - 3, : ax], ax)}


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    V, L, problems = [], [], []
    for item in spec["images"]:
        im = np.asarray(Image.open(HERE / item["image"]).convert("RGB"))
        for key, region in regions(im).items():
            want = [str(v) for v in item.get(key, [])]
            groups = group_glyphs(region)
            if key == "y":
                groups = [g for g in groups if min(b[2] for b in g) > 20]
            groups = [[b for b in g if b[4] == "d"] for g in groups]
            groups = [g for g in groups if g]
            if len(groups) != len(want) or any(len(g) != len(w) for g, w in zip(groups, want)):
                problems.append(f"{item['image']} {key}: found {[len(g) for g in groups]} glyph groups, expected {[len(w) for w in want]}")
                continue
            for g, w in zip(groups, want):
                for box, ch in zip(g, w):
                    V.append(glyph_vector(region, box))
                    L.append(int(ch))
    V = np.array(V)
    L = np.array(L)
    np.savez(HERE / "templates" / "digits.npz", vectors=V, labels=L)
    print(f"templates: {len(L)} glyphs; per digit: {dict(zip(*np.unique(L, return_counts=True)))}")
    for p in problems:
        print("SKIPPED:", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "templates" / "examples.json")
