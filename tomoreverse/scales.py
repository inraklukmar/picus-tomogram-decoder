"""Read the resistivity scale labels and the cm axes from a PiCUS image."""
import numpy as np

from .layout import find_colourbar, grey_axis_lines
from .ocr import read_numbers

TICK_STEP = 52      # PiCUS places a label every 52 of 256 colour steps (decoded rule)
NCOL = 256


def expected_labels(lo, hi):
    k = np.arange(6)
    f = np.minimum(TICK_STEP * k / NCOL, 1.0)
    f[-1] = 1.0
    return lo * (hi / lo) ** f


def read_scale_labels(im, templates):
    """Six resistivity labels (ohm m) under the colour bar, checked against the PiCUS label rule."""
    bar = find_colourbar(im)
    region = im[bar[1] + 2: bar[1] + 15]
    nums = [n for n in read_numbers(region, templates) if n["value"] is not None]
    flags = []
    if len(nums) != 6:
        flags.append(f"scale: read {len(nums)} labels, expected 6")
    vals = [n["value"] for n in nums]
    lo, hi = (vals[0], vals[-1]) if len(vals) >= 2 else (np.nan, np.nan)
    ok = False
    corrected = []
    if len(nums) == 6:
        best = _joint_decode(nums)
        if best is not None:
            vals_j, n_alt = best
            if vals_j != vals:
                corrected.append("ambiguous digits resolved by the label rule: " +
                                 ", ".join(f"{a:g}->{b:g}" for a, b in zip(vals, vals_j) if a != b))
            vals = vals_j
            lo, hi, ok = vals[0], vals[-1], True
    if not ok and len(vals) == 6 and all(v and v > 0 for v in vals):
        # fall back: solve (lo, hi) from the best-supported pair of labels
        v = np.array(vals, float)
        f = _fractions()
        best = (_matches(v, lo, hi).sum(), lo, hi)
        for i in range(6):
            for j in range(i + 1, 6):
                if f[j] == f[i]:
                    continue
                lr = (np.log(v[j]) - np.log(v[i])) / (f[j] - f[i])
                l = np.exp(np.log(v[i]) - f[i] * lr)
                m = _matches(v, l, l * np.exp(lr)).sum()
                if m > best[0]:
                    best = (m, l, l * np.exp(lr))
        n_ok, lo_b, hi_b = best
        if n_ok >= 5:
            ok = True
            exp = expected_labels(lo_b, hi_b)
            bad = np.where(~_matches(v, lo_b, hi_b))[0]
            corrected += [f"label {k + 1} read {v[k]:g}, rule gives about {exp[k]:.0f}" for k in bad]
            lo = v[0] if 0 not in bad else round(float(exp[0]))
            hi = v[5] if 5 not in bad else round(float(exp[5]))
            if 0 in bad or 5 in bad:
                flags.append("scale: an end label was estimated from the rule (about +-0.5 %)")
        else:
            flags.append("scale: labels do not follow the PiCUS label rule; check the reading")
    if corrected:
        flags.append("scale: " + "; ".join(corrected))
    if lo and hi and lo > 0 and hi / lo > WIDE_SCALE_RATIO:
        # v1.3: information only. 256 colours span hi/lo, so one colour step = (hi/lo)**(1/255) - 1.
        step = (hi / lo) ** (1 / 255) - 1
        flags.append(f"scale: very wide colour scale ({lo:g}-{hi:g}, {hi / lo:.0f}x; one colour step = "
                     f"{100 * step:.1f} %); expect larger errors")
    conf = min([n["confidence"] for n in nums], default=0.0)
    return {"labels": vals, "lo": lo, "hi": hi, "rule_ok": ok, "corrected": corrected, "confidence": conf, "bar": bar, "flags": flags}


def _fractions():
    f = np.minimum(TICK_STEP * np.arange(6) / NCOL, 1.0)
    f[-1] = 1.0
    return f


def _matches(v, lo, hi):
    e = expected_labels(lo, hi)
    return np.abs(np.asarray(v, float) - e) <= np.maximum(1.0, 0.005 * e)


def _joint_decode(nums, gap=0.25, max_combos=4096):
    """Choose, among near-tied digit readings, the six numbers that best obey the label rule.

    Every digit whose second-best class scores within `gap` of the best is treated as ambiguous
    (typically 6/8, 3/8, 5/6). All combinations are tried; the reading where all six labels
    follow the rule, with the highest total template score, wins. Returns (values, n_ambiguous)
    or None when no combination satisfies the rule.
    """
    import itertools
    options, n_amb = [], 0
    for n in nums:
        per_glyph = []
        for a in n["alternatives"]:
            if a[0][0] == ".":
                per_glyph.append([(".", 0.0)])
                continue
            top = a[0][1]
            keep = [(str(d), sc) for d, sc in a if top - sc <= gap]
            n_amb += len(keep) > 1
            per_glyph.append(keep)
        cands = []
        for combo in itertools.product(*per_glyph):
            txt = "".join(c[0] for c in combo)
            try:
                cands.append((float(txt), sum(c[1] for c in combo)))
            except ValueError:
                pass
        options.append(cands or [(n["value"] or np.nan, 0.0)])
    total = np.prod([len(o) for o in options])
    if total > max_combos:
        return None
    best = None
    for combo in itertools.product(*options):
        v = [c[0] for c in combo]
        if not all(x > 0 for x in v) or v[-1] <= v[0]:
            continue
        if _matches(v, v[0], v[-1]).all():
            sc = sum(c[1] for c in combo)
            if best is None or sc > best[0]:
                best = (sc, v)
    return None if best is None else (best[1], n_amb)


def _clear_y_ticks(region, axis_x_local):
    """Remove the short horizontal tick marks that touch the y-axis labels."""
    reg = region.copy()
    g = reg.astype(float).mean(2)
    x0 = max(axis_x_local - 7, 0)
    for y in range(reg.shape[0]):
        if (g[y, axis_x_local - 4:axis_x_local] < 215).all():      # a tick reaches the axis
            reg[y, x0:axis_x_local] = 255
    return reg


# v1.3: wider than all but ~1 % of the 120 development scans (99th percentile 44.6x)
WIDE_SCALE_RATIO = 50.0


def _fit_axis(nums, coord, tol=0.25):
    """Least-squares fit value = a + b * pixel; returns (a, b, residual_max, n).

    v1.1: axis ticks are evenly spaced, so a label that breaks the straight line is a misread
    (e.g. "10" read as "1"). While at least 3 labels remain, the worst-fitting label is dropped
    and the fit repeated, until every remaining label lies within `tol` cm of the line."""
    if len(nums) < 2:
        return None
    p = np.array([n[coord] for n in nums], float)
    v = np.array([n["value"] for n in nums], float)
    keep = np.ones(len(p), bool)
    while True:
        A = np.stack([np.ones(keep.sum()), p[keep]], 1)
        coef, *_ = np.linalg.lstsq(A, v[keep], rcond=None)
        r = np.abs(A @ coef - v[keep])
        if r.max() <= tol or keep.sum() <= 3:
            break
        keep[np.where(keep)[0][int(np.argmax(r))]] = False
    return float(coef[0]), float(coef[1]), float(r.max()), int(keep.sum())


def read_axes(im, templates):
    """Pixel -> cm calibration for x and y from the axis tick labels."""
    rows, cols = grey_axis_lines(im)
    flags = []
    if not rows or not cols:
        return {"flags": ["axes: axis lines not found"]}
    ax_y, ax_x = rows[0], cols[0]
    # x labels: below the x axis, right of the y axis
    xr = im[ax_y + 3: ax_y + 18, ax_x + 2:]
    xn = [n for n in read_numbers(xr, templates) if n["value"] is not None]
    for n in xn:
        n["x"] += ax_x + 2
    # y labels: left of the y axis, above the x axis
    yr = _clear_y_ticks(im[: ax_y - 3, : ax_x], ax_x)
    yn = [n for n in read_numbers(yr, templates) if n["value"] is not None]
    label_band_end = find_colourbar(im)[1] + 16
    yn = [n for n in yn if n["y"] > label_band_end]          # skip the scale-label row
    fx = _fit_axis(xn, "x")
    fy = _fit_axis(yn, "y")
    for name, f, ns in [("x", fx, xn), ("y", fy, yn)]:
        if f is None:
            flags.append(f"axes: fewer than 2 {name} labels read")
        elif f[2] > 0.25:
            flags.append(f"axes: {name} labels not evenly spaced (max residual {f[2]:.2f} cm)")
        elif f[3] < len(ns):
            # v1.2: information only; the fit already ignores the dropped label(s)
            flags.append(f"axes: {len(ns) - f[3]} {name} label(s) dropped as likely misread "
                         f"(read {[n['value'] for n in ns]}, fit kept {f[3]})")
    conf = min([n["confidence"] for n in xn + yn], default=0.0)
    return {"x_fit": fx, "y_fit": fy, "x_labels": [n["value"] for n in xn], "y_labels": [n["value"] for n in yn],
            "axis_row": ax_y, "axis_col": ax_x, "confidence": conf, "flags": flags}


def pixel_to_cm(axes, px, py):
    ax, bx = axes["x_fit"][:2]
    ay, by = axes["y_fit"][:2]
    return ax + bx * np.asarray(px, float), ay + by * np.asarray(py, float)
