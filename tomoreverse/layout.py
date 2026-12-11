"""Find the fixed parts of a PiCUS TreeTronic tomogram image.

Every PiCUS ERT export seen so far is a square image (539 x 539 px) with
  - a horizontal jet colour bar at the top,
  - six grey scale labels under it,
  - grey x and y axes in cm with tick marks and grey tick labels,
  - the stem section drawn in jet colours, ringed by a dark-blue line,
  - olive-green electrode dots with red electrode numbers,
  - a grey "www.PiCUS-info.com" watermark.
Positions are detected, not hard-coded, so resized or cropped figures from
publications can still be read (within limits).
"""
import numpy as np


def saturation(im):
    return im.max(2) - im.min(2)


def find_colourbar(im):
    """Return (row0, row1, x0, x1) of the colour bar near the top of the image."""
    sat = saturation(im)
    H = im.shape[0]
    rows = [y for y in range(min(int(0.2 * H), H)) if (sat[y] > 80).mean() > 0.6]
    if not rows:
        raise ValueError("colour bar not found in the top fifth of the image")
    # keep the first run of consecutive rows
    run = [rows[0]]
    for y in rows[1:]:
        if y == run[-1] + 1:
            run.append(y)
        else:
            break
    r0, r1 = run[0] + 1, run[-1] - 1 if len(run) > 3 else run[-1]   # skip anti-aliased edges
    mid = (r0 + r1) // 2
    cols = np.where(sat[mid] > 80)[0]
    return r0, r1, int(cols.min()), int(cols.max())


def colour_lut(im, bar):
    """256-entry RGB look-up table sampled along the colour bar (position 0 -> 1)."""
    r0, r1, x0, x1 = bar
    strip = im[r0:r1 + 1, x0:x1 + 1].astype(float).mean(0)       # (width, 3)
    xs = np.linspace(0, strip.shape[0] - 1, 256)
    lut = np.stack([np.interp(xs, np.arange(strip.shape[0]), strip[:, k]) for k in range(3)], 1)
    return lut


def grey_axis_lines(im, min_len_frac=0.5):
    """Rows / columns that hold the long grey axis lines (excluding the image border)."""
    H, W = im.shape[:2]
    sat = saturation(im)
    grey = (np.abs(im[..., 0].astype(int) - 160) < 45) & (sat < 25)
    rows = [y for y in range(int(0.5 * H), H - 1) if grey[y].sum() > min_len_frac * W]
    cols = [x for x in range(1, int(0.5 * W)) if grey[:, x].sum() > min_len_frac * H]
    return rows, cols
