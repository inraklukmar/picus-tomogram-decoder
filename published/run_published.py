"""Semi-automatic mode for published PiCUS figures (Paper 1, Phase C).

A person types, per panel, the first and last scale label (lo, hi) and the first axis tick value
and tick step for x and y (cm) into data/published_manual.csv. Everything else is done by the
FROZEN pipeline (tomoreverse/, unchanged): colour decoding, electrodes, outline, resistivity map.
Tick marks are found automatically (published/ticks.py) because the tick numbers are too blurred.

Usage:  python published/run_published.py
Writes: results/published/<panel>/  (meta.json, electrodes.csv, outline_cm.csv, cells.csv, raster.npz,
                                     check.png, axes_check.png)
        results/published/summary.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tomoreverse.ocr import load_templates          # noqa: E402  (frozen core)
from tomoreverse.pipeline import process            # noqa: E402  (frozen core)
from tomoreverse.scales import expected_labels      # noqa: E402
from published.ticks import calibrate               # noqa: E402

PANELS = HERE / "data" / "images" / "published" / "panels"
OUT = HERE / "results" / "published"


def axes_check(im, cal, x_first, x_step, y_first, y_step, path):
    """Draw the detected axes and ticks with the values assigned to them, for a visual check."""
    pil = Image.fromarray(im).convert("RGB")
    s = 2
    pil = pil.resize((pil.width * s, pil.height * s), Image.NEAREST)
    d = ImageDraw.Draw(pil)
    d.line((0, cal["axis_row"] * s, pil.width, cal["axis_row"] * s), fill="magenta", width=1)
    d.line((cal["axis_col"] * s, 0, cal["axis_col"] * s, pil.height), fill="magenta", width=1)
    xt = sorted(cal["x_ticks_px"])
    if len(xt) > 1:
        sp = np.median(np.diff(xt))
        for x in xt:
            v = x_first + x_step * round((x - xt[0]) / sp)
            d.line((x * s, (cal["axis_row"] - 6) * s, x * s, (cal["axis_row"] + 6) * s), fill="magenta", width=2)
            d.text((x * s - 6, (cal["axis_row"] + 8) * s), f"{v:g}", fill="magenta")
    yt = sorted(cal["y_ticks_px"], reverse=True)
    if len(yt) > 1:
        sp = np.median(np.abs(np.diff(yt)))
        for y in yt:
            v = y_first + y_step * round((yt[0] - y) / sp)
            d.line(((cal["axis_col"] - 6) * s, y * s, (cal["axis_col"] + 6) * s, y * s), fill="magenta", width=2)
            d.text(((cal["axis_col"] + 8) * s, y * s - 6), f"{v:g}", fill="magenta")
    pil.save(path)


def main():
    man = HERE / "data" / "published_manual.csv"
    if not man.exists():
        raise SystemExit("data/published_manual.csv not found: run published/crop_panels.py first")
    rows = [r for r in csv.DictReader(open(man)) if r.get("lo") and r.get("hi")]
    if not rows:
        raise SystemExit("no filled rows in data/published_manual.csv (lo, hi, x_first, x_step, y_first, y_step)")
    tpl = load_templates()
    summary = []
    for r in rows:
        f = PANELS / r["panel"]
        out = OUT / Path(r["panel"]).stem
        out.mkdir(parents=True, exist_ok=True)
        im = np.asarray(Image.open(f).convert("RGB"))
        lo, hi = float(r["lo"]), float(r["hi"])
        xf, xs, yf, ys = (float(r[k]) for k in ("x_first", "x_step", "y_first", "y_step"))
        cal = calibrate(im, xf, xs, yf, ys)
        axes_check(im, cal, xf, xs, yf, ys, out / "axes_check.png")
        if cal.get("x_fit") is None or cal.get("y_fit") is None:
            summary.append({"panel": r["panel"], "status": "failed: " + "; ".join(cal["flags"])})
            continue
        m = process(f, out, tpl, manual={"lo": lo, "hi": hi, "x_fit": cal["x_fit"], "y_fit": cal["y_fit"]})
        # the automatic label/axis readings were replaced by the manual entries: keep them only as a record
        auto = [x for x in m.get("flags", []) if x.startswith(("scale:", "axes:"))]
        m["flags"] = [x for x in m.get("flags", []) if x not in auto] + cal["flags"]
        m["auto_reading_flags_replaced_by_manual_entry"] = auto
        m["published_axes"] = {k: cal[k] for k in ("axis_row", "axis_col", "x_ticks_px", "y_ticks_px")}
        (out / "meta.json").write_text(json.dumps(m, indent=1, default=float))
        exp_mid = expected_labels(lo, hi)
        n_exp = int(r["electrodes"]) if r.get("electrodes") else None
        summary.append({
            "panel": r["panel"], "status": "ok" if not m["flags"] else "ok, with flags",
            "lo": lo, "hi": hi, "rule_labels": " ".join(f"{v:.0f}" for v in exp_mid),
            "electrodes_found": m.get("n_electrodes"), "electrodes_in_image": n_exp,
            "stem_equiv_diameter_cm": m.get("stem_equiv_diameter_cm"),
            "px_per_cm_x": round(1 / cal["x_fit"][1], 2), "px_per_cm_y": round(-1 / cal["y_fit"][1], 2),
            "aspect_distortion": round((1 / cal["x_fit"][1]) / (-1 / cal["y_fit"][1]), 3),
            "rho_median": m.get("rho_median"), "clipped_low_frac": m.get("clipped_low_frac"),
            "clipped_high_frac": m.get("clipped_high_frac"), "flags": "; ".join(m["flags"]),
        })
        print(f"{r['panel']}: {summary[-1]['status']}")
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for s in summary for k in s}, key=lambda k: list(summary[0]).index(k) if k in summary[0] else 99)
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    print(f"\n{len(summary)} panels; see results/published/summary.csv, and check axes_check.png and check.png per panel")
    print("rule_labels = the six labels the PiCUS rule predicts from your lo/hi: they should match the printed ones")


if __name__ == "__main__":
    main()
