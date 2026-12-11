"""Paper 1, Phase B: accuracy of image -> resistivity reconstruction.

Kept apart from the image pipeline. The instrument's own result files are READ IN PLACE
from your original folders (given on the command line); nothing is copied into this
project and no .model or .xlsx file is written here.

Usage:
  python validation/evaluate_truth.py setA="<folder with .model files>" setB="<folder>" ...

Outputs (validation/):
  accuracy_per_scan.csv   one row per scan
  accuracy_summary.csv    one row per dataset (template images excluded)
  bland_altman.png        recovered vs true cell resistivity, all scans
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"
OUT = HERE / "validation"
# images the digit templates were built from: reported, but excluded from the summary
TEMPLATE_IMAGES = {"20260911_072340_LT_20260911_125340", "20260917_073829_LT_20260917_130829",
                   "20260820_110913_LT_20260820_163913", "20260821_053504_LT_20260821_110504"}


def trim_count(n_cells):
    """Cells PiCUS draws in each end colour: round(0.0523 * n_cells), about 5.2 % per end.
    Empirical, from 120 scans: 22 for 424-426 cells, 23 for 432-448 (T32: 438), 24 for 454-462,
    13 for the 242-248-cell 8-electrode meshes (any factor in [0.05209, 0.05245] fits)."""
    return int(round(0.0523 * n_cells))


def ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (ma - mb) ** 2)


def scan_id(dirname):
    return dirname if dirname[:8].isdigit() else dirname.split("_", 1)[-1]


def find_truth(sid, roots):
    for label, root in roots:
        hits = list(Path(root).rglob(sid + ".model"))
        if hits:
            return label, hits[0]
    return None, None


def evaluate_scan(d, truth_file):
    t = np.loadtxt(truth_file)                                  # read in place, never copied
    cx, cy = t[:, [0, 2, 4]].mean(1) * 100, t[:, [1, 3, 5]].mean(1) * 100
    rt = t[:, 6]
    r = np.load(d / "raster.npz")
    X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
    ix = np.argmin(np.abs(X[:, None] - cx[None]), 0)
    iy = np.argmin(np.abs(Y[:, None] - cy[None]), 0)
    rec = rho[iy, ix]
    meta = json.loads((d / "meta.json").read_text())
    lo, hi = meta["scale_lo"], meta["scale_hi"]
    s = np.sort(rt)
    t_end = trim_count(len(s))
    true_lo, true_hi = s[t_end], s[len(s) - 1 - t_end]
    ok = np.isfinite(rec)
    inside = ok & (rt >= true_lo) & (rt <= true_hi)            # cells the image can represent
    e = np.log10(rec[inside]) - np.log10(rt[inside])            # log10 error, recovered - true
    step = np.log10(hi / lo) / 255.0                            # one colour step of this image, in log10
    e_steps = np.abs(e) / step
    x1, y1, x2, y2, x3, y3 = (t[:, k] * 100 for k in range(6))
    area_true = 0.5 * np.abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)).sum()
    d_true = 2 * np.sqrt(area_true / np.pi)
    n_elec_expected = 8 if len(rt) < 350 else 12
    row = {
        "scan": scan_id(d.name), "template_image": scan_id(d.name) in TEMPLATE_IMAGES,
        "cells": len(rt), "trim_per_end": t_end, "cells_beyond_scale": int((~((rt >= true_lo) & (rt <= true_hi))).sum()),
        "cells_compared": int(inside.sum()), "cells_missed_at_rim": int((~ok).sum()),
        "labels_correct": bool(abs(lo - round(true_lo)) <= 1 and abs(hi - round(true_hi)) <= 1),
        "scale_read": f"{lo:g}/{hi:g}", "scale_true": f"{true_lo:.0f}/{true_hi:.0f}",
        "electrodes_found": meta.get("n_electrodes"), "electrodes_expected": n_elec_expected,
        "stem_diam_image_cm": meta.get("stem_equiv_diameter_cm"), "stem_diam_true_cm": round(float(d_true), 2),
        "stem_diam_err_cm": round(float(meta.get("stem_equiv_diameter_cm", np.nan) - d_true), 2),
        "r_log": round(float(np.corrcoef(np.log10(rec[inside]), np.log10(rt[inside]))[0, 1]), 4),
        "ccc_log": round(float(ccc(np.log10(rec[inside]), np.log10(rt[inside]))), 4),
        "mae_pct": round(float((10 ** np.mean(np.abs(e)) - 1) * 100), 2),
        "rmse_pct": round(float((10 ** np.sqrt(np.mean(e ** 2)) - 1) * 100), 2),
        "bias_pct": round(float((10 ** np.mean(e) - 1) * 100), 2),
        "colour_step_pct": round(float((10 ** step - 1) * 100), 3),
        "median_err_colour_steps": round(float(np.median(e_steps)), 2),
        "p95_err_colour_steps": round(float(np.percentile(e_steps, 95)), 2),
        "flags": "; ".join(meta.get("flags", [])),
    }
    return row, e


def main(args):
    roots = []
    for a in args:
        label, _, path = a.partition("=")
        roots.append((label if path else "data", path or label))
    rows, errs = [], {}
    for d in sorted(p for p in RESULTS.iterdir() if (p / "raster.npz").exists()):
        label, tf = find_truth(scan_id(d.name), roots)
        if tf is None:
            continue
        row, e = evaluate_scan(d, tf)
        row["dataset"] = label
        rows.append(row)
        if not row["template_image"]:
            errs.setdefault(label, []).append(e)
    if not rows:
        raise SystemExit("no matching scans found; check the folder paths")
    OUT.mkdir(exist_ok=True)
    keys = ["dataset"] + [k for k in rows[0] if k != "dataset"]
    with open(OUT / "accuracy_per_scan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summ = []
    for label in [l for l, _ in roots] + ["all"]:
        sel = [r for r in rows if not r["template_image"] and (label == "all" or r["dataset"] == label)]
        if not sel:
            continue
        e = np.concatenate([x for l, v in errs.items() if label in ("all", l) for x in v])
        md, sd = float(np.mean(e)), float(np.std(e, ddof=1))
        summ.append({
            "dataset": label, "scans": len(sel),
            "labels_correct": f"{sum(r['labels_correct'] for r in sel)}/{len(sel)}",
            "electrodes_correct": f"{sum(r['electrodes_found'] == r['electrodes_expected'] for r in sel)}/{len(sel)}",
            "stem_diam_err_cm_median": round(float(np.median([r["stem_diam_err_cm"] for r in sel])), 2),
            "cells_compared": int(sum(r["cells_compared"] for r in sel)),
            "cells_beyond_scale_pct": round(100 * sum(r["cells_beyond_scale"] for r in sel) / sum(r["cells"] for r in sel), 1),
            "r_log_median": round(float(np.median([r["r_log"] for r in sel])), 4),
            "colour_step_pct_median": round(float(np.median([r["colour_step_pct"] for r in sel])), 3),
            "err_colour_steps_median": round(float(np.median([r["median_err_colour_steps"] for r in sel])), 2),
            "ccc_log_median": round(float(np.median([r["ccc_log"] for r in sel])), 4),
            "mae_pct_all_cells": round(float((10 ** np.mean(np.abs(e)) - 1) * 100), 2),
            "rmse_pct_all_cells": round(float((10 ** np.sqrt(np.mean(e ** 2)) - 1) * 100), 2),
            "ba_bias_pct": round(float((10 ** md - 1) * 100), 2),
            "ba_loa_pct": f"{(10 ** (md - 1.96 * sd) - 1) * 100:.1f} to {(10 ** (md + 1.96 * sd) - 1) * 100:.1f}",
        })
    with open(OUT / "accuracy_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e_all = np.concatenate([x for v in errs.values() for x in v])
    md, sd = e_all.mean(), e_all.std(ddof=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist((10 ** e_all - 1) * 100, bins=120, range=(-30, 30), color="grey")
    for v, ls in [(md, "-"), (md - 1.96 * sd, "--"), (md + 1.96 * sd, "--")]:
        ax.axvline((10 ** v - 1) * 100, color="k", ls=ls, lw=1)
    ax.set_xlabel("Recovered minus true resistivity (% of true)")
    ax.set_ylabel("Cells")
    ax.set_title(f"Bland–Altman, {len(e_all)} cells: bias and 95% limits")
    fig.tight_layout()
    fig.savefig(OUT / "bland_altman.png", dpi=150)

    for s in summ:
        print(s)
    print(f"\nwritten: {OUT / 'accuracy_per_scan.csv'}, accuracy_summary.csv, bland_altman.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
