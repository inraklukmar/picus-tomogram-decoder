"""Axis calibration for published PiCUS panels whose tick numbers are too blurred to read.

The tick MARKS survive resampling even when the numbers do not. We find the axis lines and the
evenly spaced tick marks on them; a person supplies only the first tick value and the tick step
(e.g. 0 and 5 cm). Returns fits in the same form as tomoreverse.scales.read_axes:
(a, b, max_residual, n) with value_cm = a + b * pixel.
"""
import numpy as np


def _greyish(im):
    a = im.astype(int)
    sat = a.max(2) - a.min(2)
    g = a.mean(2)
    return (sat < 30) & (g > 60) & (g < 235)


def _clusters(idx, gap=2):
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def _regular(pos):
    """Keep the longest run of tick positions with near-constant spacing."""
    pos = sorted(pos)
    if len(pos) < 3:
        return pos
    d = np.diff(pos)
    step = np.median(d)
    keep = [pos[0]]
    for p in pos[1:]:
        if abs((p - keep[-1]) - step) <= 0.15 * step:
            keep.append(p)
        elif p - keep[-1] > 1.5 * step and abs(((p - keep[-1]) / step) - round((p - keep[-1]) / step)) < 0.15:
            keep.append(p)                     # a hidden tick in between
        elif len(keep) == 1:
            keep = [p]
    return keep


def _ticks_x(gr, row, ax_col):
    below = gr[row + 1: row + 5].sum(0)
    xt = [x for x in _clusters(np.where(below >= 3)[0]) if x > ax_col - 3]
    return _regular(xt)


def _ticks_y(gr, col, ax_row):
    left = gr[:, max(col - 5, 0): col].sum(1)
    yt = [y for y in _clusters(np.where(left >= 3)[0]) if y < ax_row + 3]
    return _regular(yt)


def find_axes_and_ticks(im):
    """Axis lines are faint after resampling and the panel frame looks like an axis; the real
    axes are the long grey lines that carry evenly spaced tick marks."""
    H, W = im.shape[:2]
    gr = _greyish(im)
    col_counts = gr[:, : int(0.3 * W)].sum(0)
    col_cands = [c for c in np.argsort(col_counts)[::-1][:12] if col_counts[c] > 0.3 * H and c > 1]
    row_counts = gr[int(0.55 * H):].sum(1)
    row_cands = [int(0.55 * H) + r for r in np.argsort(row_counts)[::-1][:12] if row_counts[r] > 0.4 * W]
    best = None
    for c in col_cands or [int(np.argmax(col_counts))]:
        for r in row_cands or [int(0.55 * H) + int(np.argmax(row_counts))]:
            if r >= H - 5:
                continue
            xt, yt = _ticks_x(gr, r, c), _ticks_y(gr, c, r)
            score = len(xt) + len(yt)
            if best is None or score > best[0]:
                best = (score, r, c, xt, yt)
    _, ax_row, ax_col, xt, yt = best
    return ax_row, ax_col, xt, yt


def calibrate(im, x_first, x_step, y_first, y_step):
    """Pixel -> cm fits from tick marks plus the first tick value and step given by a person."""
    ax_row, ax_col, xt, yt = find_axes_and_ticks(im)
    out = {"axis_row": ax_row, "axis_col": ax_col, "x_ticks_px": xt, "y_ticks_px": yt, "flags": []}
    for name, ticks, first, step, reverse in [("x", xt, x_first, x_step, False), ("y", yt, y_first, y_step, True)]:
        if len(ticks) < 2:
            out[f"{name}_fit"] = None
            out["flags"].append(f"published axes: fewer than 2 {name} ticks found")
            continue
        t = sorted(ticks, reverse=reverse)                 # y ticks count upward from the bottom
        sp = np.median(np.abs(np.diff(t)))
        k = np.round(np.abs(np.array(t) - t[0]) / sp)       # tick index, robust to a skipped tick
        val = first + step * k
        A = np.stack([np.ones(len(t)), np.array(t, float)], 1)
        coef, *_ = np.linalg.lstsq(A, val, rcond=None)
        res = float(np.abs(A @ coef - val).max())
        out[f"{name}_fit"] = (float(coef[0]), float(coef[1]), res, len(t))
        if res > 0.25 * abs(step):
            out["flags"].append(f"published axes: {name} ticks uneven (max residual {res:.2f} cm)")
    return out
