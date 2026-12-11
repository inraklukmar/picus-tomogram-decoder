"""Process one PiCUS tomogram image: JPG in, reconstructed resistivity section out."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .layout import colour_lut, find_colourbar
from .ocr import load_templates
from .scales import read_axes, read_scale_labels, pixel_to_cm
from .decode import decode
from . import geometry


def process(image_path, out_dir, templates=None, manual=None):
    """manual: optional dict with 'lo', 'hi' (scale ends) and/or 'x_fit', 'y_fit' to override readings."""
    templates = templates or load_templates()
    image_path, out_dir = Path(image_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = np.asarray(Image.open(image_path).convert("RGB"))
    meta = {"image": image_path.name, "size_px": list(im.shape[:2]), "flags": []}

    bar = find_colourbar(im)
    lut = colour_lut(im, bar)
    sc = read_scale_labels(im, templates)
    ax = read_axes(im, templates)
    meta["flags"] += sc["flags"] + ax["flags"]
    if manual:
        for k in ("lo", "hi"):
            if k in manual:
                sc[k] = manual[k]
        for k in ("x_fit", "y_fit"):
            if k in manual:
                ax[k] = manual[k]
        meta["manual_override"] = manual
    meta.update({"scale_labels": sc["labels"], "scale_lo": sc["lo"], "scale_hi": sc["hi"],
                 "scale_rule_ok": sc["rule_ok"], "scale_confidence": round(sc["confidence"], 3),
                 "x_labels": ax.get("x_labels"), "y_labels": ax.get("y_labels"),
                 "x_fit": ax.get("x_fit"), "y_fit": ax.get("y_fit"), "axis_confidence": round(ax.get("confidence", 0), 3)})
    if not (np.isfinite(sc["lo"]) and ax.get("x_fit") and ax.get("y_fit")):
        meta["status"] = "failed: scale or axes not read (add a manual entry)"
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
        return meta

    dec = decode(im, lut, sc["lo"], sc["hi"], top_row=bar[1] + 14)
    els, f_el = geometry.electrodes(im, dec["stem"], ax)
    meta["flags"] += f_el
    poly = geometry.outline(dec["stem"], ax)
    cells, lab = geometry.cells(dec, ax)

    # summary numbers
    d = dec["rho"][dec["interior"]]
    n_int = dec["interior"].sum()
    meta.update({
        "status": "ok" if not meta["flags"] else "ok, with flags",
        "n_electrodes": len(els),
        "stem_area_cm2": round(geometry.polygon_area(poly), 2),
        "stem_equiv_diameter_cm": round(2 * np.sqrt(geometry.polygon_area(poly) / np.pi), 2),
        "rho_median": round(float(np.median(d)), 1),
        "clipped_low_frac": round(float(dec["clipped_low"].sum() / n_int), 4),
        "clipped_high_frac": round(float(dec["clipped_high"].sum() / n_int), 4),
        "overlay_px_filled": dec["filled_px"],
        "n_cells": len(cells),
    })

    # outputs (no .model / .xlsx; plain CSV, NPZ, PNG, JSON)
    import csv
    with open(out_dir / "electrodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["electrode", "x_cm", "y_cm", "x_px", "y_px"])
        w.writeheader()
        w.writerows(els)
    np.savetxt(out_dir / "outline_cm.csv", poly, delimiter=",", header="x_cm,y_cm", comments="", fmt="%.3f")
    if cells:
        with open(out_dir / "cells.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cells[0].keys()))
            w.writeheader()
            w.writerows(cells)
    H, W = dec["rho"].shape
    X, Y = pixel_to_cm(ax, np.arange(W), np.arange(H))
    np.savez_compressed(out_dir / "raster.npz", rho=dec["rho"].astype(np.float32), x_cm=X, y_cm=Y,
                        interior=dec["interior"], clipped_low=dec["clipped_low"], clipped_high=dec["clipped_high"])
    _check_figure(im, dec, els, poly, ax, meta, out_dir / "check.png")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


def _check_figure(im, dec, els, poly, ax, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, a = plt.subplots(1, 2, figsize=(11, 5.2))
    a[0].imshow(im)
    a[0].set_title("Input image")
    H, W = dec["rho"].shape
    X, Y = pixel_to_cm(ax, np.arange(W), np.arange(H))
    m = a[1].pcolormesh(X, Y, np.ma.masked_invalid(dec["rho"]), cmap="jet",
                        norm=LogNorm(meta["scale_lo"], meta["scale_hi"]), shading="auto")
    a[1].plot(poly[:, 0], poly[:, 1], "k-", lw=0.8)
    for e in els:
        a[1].plot(e["x_cm"], e["y_cm"], "o", ms=5, mfc="white", mec="k")
        a[1].annotate(str(e["electrode"]), (e["x_cm"], e["y_cm"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    a[1].set_aspect("equal")
    a[1].set_xlabel("x (cm)")
    a[1].set_ylabel("y (cm)")
    a[1].set_title(f"Recovered resistivity (ohm m), {meta['n_electrodes']} electrodes")
    fig.colorbar(m, ax=a[1], shrink=0.8)
    if meta["flags"]:
        fig.text(0.01, 0.01, "; ".join(meta["flags"]), fontsize=7, color="red")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
