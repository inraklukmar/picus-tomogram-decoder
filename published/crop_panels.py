"""Cut a published multi-panel figure into single PiCUS tomogram panels.

Each PiCUS panel starts with its horizontal jet colour bar (dark blue on the left, dark red on the
right). The cutter finds every such bar, takes the panel below it (down to the next bar in the
same column, or the image bottom) and rescales it so the bar is 539 px wide, the native PiCUS
export width, so the frozen pipeline sees pixel sizes it was built for.

Usage:  python published/crop_panels.py data/images/published/divakara2026_fig3.png
Writes: data/images/published/panels/<figure>_pN.png       (panels, numbered left-to-right, top-to-bottom)
        data/images/published/panels/<figure>_labels.png    (enlarged scale-label strips, for reading the labels)
        data/images/published/panels/<figure>_sheet.png     (overview: which panel is which)
        data/published_manual.csv                           (rows to fill in; existing rows are kept)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent.parent
NATIVE_W = 539


def find_bars(im, min_frac=0.12):
    """Thin horizontal strips whose colour runs from blue (left end) to red (right end)."""
    a = im.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    sat = a.max(2) - a.min(2)
    mask = sat > 80
    lab, n = ndimage.label(mask)
    bars = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        if w < min_frac * im.shape[1] or h > 0.06 * w or h < 3:
            continue
        mid = (y0 + y1) // 2
        left = a[mid, x0 + 2: x0 + max(4, w // 40)].mean(0)
        right = a[mid, x1 - max(4, w // 40): x1 - 2].mean(0)
        centre = a[mid, x0 + w // 2 - 2: x0 + w // 2 + 2].mean(0)
        blue_left = left[2] > left[0] + 60
        red_right = right[0] > right[2] + 60
        greenish_mid = centre[1] > 120
        if blue_left and red_right and greenish_mid:
            bars.append((y0, y1, x0, x1))
    return bars


def panels_from_bars(im, bars):
    H = im.shape[0]
    out = []
    for (y0, y1, x0, x1) in bars:
        below = [b for b in bars if b[0] > y1 + 10 and min(x1, b[3]) - max(x0, b[2]) > 0.5 * (x1 - x0)]
        bottom = min([b[0] for b in below], default=H) - 3
        out.append((x0, y0, x1, bottom))
    out.sort(key=lambda p: (round(p[1] / 50), p[0]))         # row-major order
    return out


def main(fig_path):
    fig_path = Path(fig_path)
    im = np.asarray(Image.open(fig_path).convert("RGB"))
    bars = find_bars(im)
    boxes = panels_from_bars(im, bars)
    if not boxes:
        raise SystemExit("no PiCUS colour bars found")
    out_dir = fig_path.parent / "panels"
    out_dir.mkdir(exist_ok=True)
    pil = Image.fromarray(im)
    names, strips = [], []
    for k, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        crop = pil.crop((x0, y0, x1, y1))
        s = NATIVE_W / crop.width
        crop = crop.resize((NATIVE_W, max(1, round(crop.height * s))), Image.LANCZOS)
        name = f"{fig_path.stem}_p{k}.png"
        crop.save(out_dir / name)
        names.append(name)
        strip = pil.crop((x0, y0, x1, min(y1, y0 + int(0.07 * (x1 - x0)) + 8)))
        strips.append(strip.resize((1400, round(strip.height * 1400 / strip.width)), Image.LANCZOS))
    # enlarged label strips, one under another, numbered
    hh = sum(s.height + 28 for s in strips)
    sheet = Image.new("RGB", (1400, hh), "white")
    d = ImageDraw.Draw(sheet)
    y = 0
    for k, s in enumerate(strips, start=1):
        d.text((4, y + 4), f"panel p{k}", fill="black")
        sheet.paste(s, (0, y + 24))
        y += s.height + 28
    sheet.save(out_dir / f"{fig_path.stem}_labels.png")
    # overview with panel numbers
    ov = pil.copy()
    d = ImageDraw.Draw(ov)
    for k, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        d.rectangle((x0, y0, x1, y1), outline="magenta", width=6)
        d.text((x0 + 20, y0 + 30), f"p{k}", fill="magenta")
    ov.thumbnail((1600, 1600))
    ov.save(out_dir / f"{fig_path.stem}_sheet.png")
    # manual-entry CSV
    csv_path = HERE / "data" / "published_manual.csv"
    cols = ["panel", "lo", "hi", "x_first", "x_step", "y_first", "y_step", "electrodes", "source"]
    rows = list(csv.DictReader(open(csv_path))) if csv_path.exists() else []
    have = {r["panel"] for r in rows}
    for n in names:
        if n not in have:
            rows.append({"panel": n, "lo": "", "hi": "", "x_first": "", "x_step": "", "y_first": "",
                         "y_step": "", "electrodes": "", "source": fig_path.name})
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(names)} panels cut from {fig_path.name} -> {out_dir}")
    print(f"fill in {csv_path.name}: lo and hi = first and last scale label; x_first/x_step and "
          f"y_first/y_step = the first axis tick value and the tick spacing (cm); electrodes = count in the image")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for f in sys.argv[1:]:
        main(f)
