"""Figures for Paper 1 (Measurement Science and Technology).

Reads only: results/, results_holdout/, results/published/, validation/, validation_holdout/,
the images in data/, and the PiCUS .model files IN PLACE (never copied).
Writes only: figures/fig1..fig6 PNG files and figures/captions.txt. No model or Excel files.

Usage (Anaconda Prompt, env ertimg, from the ERT_TomogramReverse folder):
    python figures\\make_figures.py
The .model folders are given on the command line (they are read in place, never copied):
    python figures\\make_figures.py dev="<folder>" dev="<folder>" holdout="<folder>" ...
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from validation.evaluate_truth import find_truth, trim_count, scan_id, TEMPLATE_IMAGES  # noqa: E402  frozen

OUT = HERE / "figures"
DEV_ROOTS = []   # folders holding the development .model files: pass dev="<folder>" (one per folder)
HOLD_ROOTS = []  # folders holding the held-out .model files: pass holdout="<folder>"

# ---- style: MST page width 7.2 in, column 3.5 in; smallest text 7 pt -------------------------------
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "xtick.direction": "out", "ytick.direction": "out", "image.cmap": "viridis"})
GREY, LIGHT, BLUE, ORANGE, INK = "#8c8c8c", "#cfcfcf", "#1f5fa8", "#d9822b", "#222222"
RHO = "Resistivity (Ω·m)"
captions = []


def letter(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name, caption):
    fig.savefig(OUT / name)
    plt.close(fig)
    captions.append(f"{name}\n" + textwrap.fill(caption, 110) + "\n")
    print("written:", OUT / name)


# ---- data ---------------------------------------------------------------------------------------
def per_scan(valid_dir):
    df = pd.read_csv(HERE / valid_dir / "accuracy_per_scan.csv")
    df = df[~df["template_image"].astype(bool)].drop_duplicates("scan").copy()
    fl = df["flags"].fillna("")
    df["kind"] = np.where(fl.str.contains("very wide"), "wide scale",
                          np.where(fl.str.contains("axes:|scale:"), "axis or label warning", "no warning"))
    return df


def truth_of(sid, roots):
    """The frozen find_truth takes (label, folder) pairs and returns (label, file)."""
    return find_truth(sid, [(str(i), r) for i, r in enumerate(roots)])[1]


def result_dirs(res):
    return {scan_id(d.name): d for d in sorted((HERE / res).iterdir()) if (d / "raster.npz").exists()}


def sample(rdir, truth):
    """Same sampling as validation/evaluate_truth.py: decoded raster at each cell centroid."""
    t = np.loadtxt(truth)
    cx, cy = t[:, [0, 2, 4]].mean(1) * 100, t[:, [1, 3, 5]].mean(1) * 100
    rt = t[:, 6]
    r = np.load(rdir / "raster.npz")
    X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
    rec = rho[np.argmin(np.abs(Y[:, None] - cy[None]), 0), np.argmin(np.abs(X[:, None] - cx[None]), 0)]
    s = np.sort(rt)
    k = trim_count(len(s))
    inside = np.isfinite(rec) & (rt >= s[k]) & (rt <= s[len(s) - 1 - k])
    return t, rt, rec, inside


def collect(df, res, roots):
    dirs = result_dirs(res)
    cells, trims = [], []
    for _, row in df.iterrows():
        d, truth = dirs.get(row["scan"]), truth_of(row["scan"], roots)
        if d is None or truth is None:
            continue
        t, rt, rec, inside = sample(d, truth)
        cells.append(pd.DataFrame({"true": rt[inside], "rec": rec[inside]}))
        meta = json.loads((d / "meta.json").read_text())
        s = np.sort(rt)
        k = trim_count(len(s))
        # printed labels are whole numbers and neighbouring cells often differ by < 1 ohm m, so an end
        # read within 1 ohm m of the rule's value counts as the rule's index; otherwise the nearest index
        t_lo = k if abs(s[k] - meta["scale_lo"]) <= 1 else int(np.argmin(np.abs(s - meta["scale_lo"])))
        t_hi = k if abs(s[len(s) - 1 - k] - meta["scale_hi"]) <= 1 else \
            len(s) - 1 - int(np.argmin(np.abs(s - meta["scale_hi"])))
        trims.append({"scan": row["scan"], "n": len(s), "t_lo": t_lo, "t_hi": t_hi, "kind": row["kind"]})
    return pd.concat(cells, ignore_index=True), pd.DataFrame(trims)


def ba_stats(c):
    e = np.log10(c["rec"] / c["true"])
    pct = lambda v: (10 ** v - 1) * 100  # noqa: E731
    return pct(e.mean()), pct(e.mean() - 1.96 * e.std()), pct(e.mean() + 1.96 * e.std()), len(e)


# ---- Figure 1: pipeline -------------------------------------------------------------------------
def fig1():
    steps = ["PiCUS\nimage", "Layout\n(bar, axes)", "Scale labels\n(digit reader)",
             "Scale ends\n(colour rule)", "Axes\n(robust fit)", "Electrodes\nand outline",
             "Resistivity\nmodel"]
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.set_axis_off()
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 1.55)
    w, h, y0 = 0.84, 0.62, 0.78
    for i, s in enumerate(steps):
        x = i + 0.08
        end = i in (0, 6)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=BLUE if end else "none", alpha=0.12 if end else 1, ec="none"))
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="none", ec=BLUE if end else GREY, lw=1.4 if end else 0.9))
        ax.text(x + w / 2, y0 + h / 2, s, ha="center", va="center", fontsize=7, color=INK)
        if i < 6:
            ax.annotate("", xy=(i + 1.07, y0 + h / 2), xytext=(x + w + 0.02, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, shrinkA=0, shrinkB=0))
    ax.plot([2.5, 5.5], [0.42, 0.42], color=GREY, lw=0.9)
    for xi in (2.5, 3.5, 4.5, 5.5):
        ax.plot([xi, xi], [0.42, y0 - 0.03], color=GREY, lw=0.9, ls=":")
    ax.text(4.0, 0.3, "warnings: label rule, dropped axis label, very wide scale, unusual electrode count",
            ha="center", va="top", fontsize=7, color=GREY)
    save(fig, "fig1_pipeline.png",
         "Figure 1. The decoding pipeline. Each step reads one part of a PiCUS tomogram image; no model file is "
         "used. Steps 3-6 attach warnings when a reading is doubtful; the pipeline finishes and reports them.")


# ---- Figure 2: colour rule on development and held-out meshes --------------------------------------
def fig2(tr_dev, tr_hold):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    n = np.arange(200, 1201)
    ax.plot(n, np.round(0.0523 * n), color=INK, lw=0.9, zorder=1)
    ax.text(620, 40, "t = round(0.0523 n)", ha="right", va="bottom", fontsize=7, color=INK)
    for tr, c, lab in [(tr_dev, GREY, f"development ({len(tr_dev)} scans)"),
                       (tr_hold, BLUE, f"held-out ({len(tr_hold)} scans)")]:
        both = np.r_[tr["t_lo"], tr["t_hi"]]
        nn = np.r_[tr["n"], tr["n"]]
        ax.scatter(nn, both, s=9, color=c, alpha=0.6, lw=0, label=lab, zorder=2)
    big = tr_hold[tr_hold["n"] > 700]                     # 18- and 24-electrode meshes: off the rule (Q1)
    ax.scatter(np.r_[big["n"], big["n"]], np.r_[big["t_lo"], big["t_hi"]], s=34, facecolor="none",
               edgecolor="#C44E52", lw=1.0, zorder=3, label="large meshes off the rule")
    ax.set_xlabel("Cells in the mesh, n")
    ax.set_ylabel("Cells beyond each scale end")
    ax.legend(loc="upper left", handletextpad=0.2)
    ax.margins(0.04)
    ok = lambda tr: int(((tr["t_lo"] == np.round(0.0523 * tr["n"])) & (tr["t_hi"] == np.round(0.0523 * tr["n"]))).sum())  # noqa: E731
    save(fig, "fig2_colour_rule.png",
         f"Figure 2. Cells lying beyond each end of the colour scale, against mesh size. Points: the scale ends read "
         f"from each image, located in the sorted true resistivities of that scan (low and high end both shown); "
         f"an end read within 1 \u03a9\u00b7m of the rule's value sits on the line, since printed labels are whole "
         f"numbers. Line: the colour rule of [Biosystems Engineering paper]. Both ends on the line: {ok(tr_dev)} of "
         f"{len(tr_dev)} development and {ok(tr_hold)} of {len(tr_hold)} held-out scans.")


# ---- Figure 3: one worked scan --------------------------------------------------------------------
def fig3(hold):
    biggest = hold["dataset"].value_counts().idxmax()           # the largest held-out set
    sel = hold[(hold["dataset"] == biggest) & (hold["kind"] == "no warning")]
    row = sel.iloc[(sel["mae_pct"] - sel["mae_pct"].median()).abs().argsort().iloc[0]]
    sid = row["scan"]
    d = result_dirs("results_holdout")[sid]
    truth = truth_of(sid, HOLD_ROOTS)
    img = next((HERE / "data" / "images_holdout").glob(f"*{sid}*.jpg"))
    t, rt, rec, inside = sample(d, truth)
    meta = json.loads((d / "meta.json").read_text())
    lo, hi = meta["scale_lo"], meta["scale_hi"]
    r = np.load(d / "raster.npz")
    X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
    xy = t[:, :6].reshape(-1, 3, 2) * 100
    tri = mtri.Triangulation(xy[:, :, 0].ravel(), xy[:, :, 1].ravel(), np.arange(3 * len(t)).reshape(-1, 3))
    norm = LogNorm(lo, hi)
    err = np.where(inside, (rec / rt - 1) * 100, np.nan)

    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1, 1, 1], "wspace": 0.32})
    axs[0].imshow(Image.open(img))
    axs[0].set_axis_off()
    axs[0].set_title("PiCUS image")
    im = axs[1].imshow(np.ma.masked_invalid(rho), norm=norm, extent=[X[0], X[-1], Y[-1], Y[0]])
    axs[1].set_title("Decoded")
    axs[2].tripcolor(tri, facecolors=np.clip(rt, lo, hi), norm=norm, edgecolors="none")
    axs[2].set_title("Model file")
    m = np.isfinite(err)
    if (~m).any():
        axs[3].tripcolor(mtri.Triangulation(tri.x, tri.y, tri.triangles[~m]), facecolors=np.zeros((~m).sum()),
                         cmap=ListedColormap([LIGHT]), edgecolors="none")
    ie = axs[3].tripcolor(mtri.Triangulation(tri.x, tri.y, tri.triangles[m]), facecolors=err[m],
                          norm=TwoSlopeNorm(0, -20, 20), cmap="RdBu_r", edgecolors="none")
    axs[3].set_title("Error")
    for a in axs[1:]:
        a.set_aspect("equal")
        a.set_xlabel("x (cm)")
    axs[1].set_ylabel("y (cm)", labelpad=1)
    for a in axs[2:]:
        a.set_xlim(axs[1].get_xlim())
        a.set_ylim(axs[1].get_ylim())
        a.set_yticklabels([])
    cb = fig.colorbar(im, ax=axs[1:3], orientation="horizontal", fraction=0.05, pad=0.28, aspect=40)
    cb.set_label(RHO)
    cb2 = fig.colorbar(ie, ax=axs[3], orientation="horizontal", fraction=0.05, pad=0.28, extend="both")
    cb2.set_label("Image − truth (%)")
    cb2.set_ticks([-20, 0, 20])
    for a, s in zip(axs, "abcd"):
        letter(a, s)
    save(fig, "fig3_worked_scan.png",
         f"Figure 3. One held-out scan, decoded ({sid}; set {biggest}; chosen as the unwarned scan of that set "
         f"closest to its median error). (a) The PiCUS image. (b) Resistivity decoded from the image alone. "
         f"(c) The instrument's model file, with values beyond the scale ends shown at the end colour. (d) Error per "
         f"cell; grey cells lie beyond the scale ends and are not scored. {int(inside.sum())} of {len(rt)} cells "
         f"scored; r = {row['r_log']:.3f} on log resistivity; mean absolute error {row['mae_pct']:.1f}%. "
         f"Scale {lo:g}-{hi:g} Ω·m.")


# ---- Figure 4: Bland-Altman, development and held-out ----------------------------------------------
def fig4(c_dev, c_hold):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, c, title in [(axs[0], c_dev, "Development scans"), (axs[1], c_hold, "Held-out scans")]:
        x = np.sqrt(c["rec"] * c["true"])
        y = (c["rec"] / c["true"] - 1) * 100
        ax.hexbin(x, y.clip(-60, 80), xscale="log", gridsize=70, bins="log", cmap="Greys", mincnt=1,
                  linewidths=0)
        bias, l1, l2, n = ba_stats(c)
        for v, ls in [(bias, "-"), (l1, "--"), (l2, "--")]:
            ax.axhline(v, color=BLUE, lw=0.9, ls=ls)
        ax.text(0.98, 0.97, f"bias {bias:+.1f}%\nlimits {l1:.1f} to +{l2:.1f}%\n{n:,} cells".replace(",", " "),
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=BLUE)
        ax.set_title(title)
        ax.set_xlabel("Mean of image and truth (Ω·m)")
        ax.set_ylim(-60, 80)
    axs[0].set_ylabel("Image − truth (%)")
    letter(axs[0], "a")
    letter(axs[1], "b")
    save(fig, "fig4_bland_altman.png",
         f"Figure 4. Cell-by-cell agreement between decoded and true resistivity (Bland-Altman; geometric mean on x, "
         f"difference as a percentage of truth on y; shading = number of cells, log scale). Solid line: bias; dashed "
         f"lines: 95% limits of agreement, computed on log resistivity. Only cells inside the scale ends are scored. "
         f"(a) 120 development scans; (b) 163 unique held-out scans. Frozen pipeline version 1.3.")


# ---- Figure 5: error against colour-step size, warnings marked -------------------------------------
def fig5(dev, hold):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.scatter(dev["colour_step_pct"], dev["mae_pct"], s=7, color=LIGHT, lw=0, label="development, all", zorder=1)
    style = {"no warning": (GREY, "o"), "axis or label warning": (BLUE, "o"), "wide scale": (ORANGE, "o")}
    for k, (c, mk) in style.items():
        s = hold[hold["kind"] == k]
        big = s["cells"] > 600
        ax.scatter(s.loc[~big, "colour_step_pct"], s.loc[~big, "mae_pct"], s=12, color=c, marker=mk, lw=0,
                   label=f"held-out, {k} ({len(s)})", zorder=3)
        ax.scatter(s.loc[big, "colour_step_pct"], s.loc[big, "mae_pct"], s=22, facecolor="none", edgecolor=c,
                   marker="^", lw=0.9, zorder=3)
    ok = hold[hold["kind"] == "no warning"]
    k = float(np.sum(ok["colour_step_pct"] * ok["mae_pct"]) / np.sum(ok["colour_step_pct"] ** 2))
    xs = np.linspace(0.12, 2.4, 60)
    ax.plot(xs, k * xs, color=INK, lw=0.8, ls="--", zorder=2)
    ax.text(2.4, k * 2.4 * 1.08, f"error \u2248 {k:.1f} colour steps", ha="right", va="bottom", fontsize=7, color=INK)
    ax.axhline(10, color=GREY, lw=0.7, ls=":")
    ax.text(0.12, 10.6, "10%", fontsize=7, color=GREY)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("One colour step of the scale (%)")
    ax.set_ylabel("Mean absolute error per scan (%)")
    ax.scatter([], [], s=22, facecolor="none", edgecolor=GREY, marker="^", label="mesh > 600 cells")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2, handletextpad=0.1, columnspacing=0.8,
              fontsize=7)
    ax.margins(0.04)
    hi = hold["mae_pct"] > 10
    save(fig, "fig5_error_vs_colour_step.png",
         f"Figure 5. Error per scan against the size of one colour step, (rho_hi/rho_lo)^(1/255) - 1. Dashed line: "
         f"error proportional to step size, fitted through the origin to the unwarned held-out scans (about {k:.1f} "
         f"steps): wider scales give larger errors even when every reading is right. Held-out scans are coloured by the "
         f"warning the pipeline attached (version 1.3); triangles mark meshes of more than 600 cells (16-24 "
         f"electrodes). All {int(hi.sum())} held-out scans above 10% error carry a warning; unwarned held-out scans "
         f"reach at most {hold.loc[hold['kind'] == 'no warning', 'mae_pct'].max():.1f}%.")


# ---- Figure 6: published panels ------------------------------------------------------------------
def fig6():
    summ = pd.read_csv(HERE / "results" / "published" / "summary.csv")
    summ = summ[summ["panel"].str.startswith("divakara")].reset_index(drop=True)
    if summ.empty:
        print("fig6 skipped: no published panels found")
        return
    norm = LogNorm(summ["lo"].min(), summ["hi"].max())
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), gridspec_kw={"wspace": 0.12, "hspace": 0.35})
    for a, (_, s) in zip(axs.ravel(), summ.iterrows()):
        d = HERE / "results" / "published" / Path(s["panel"]).stem
        r = np.load(d / "raster.npz")
        X, Y = r["x_cm"], r["y_cm"]
        im = a.imshow(np.ma.masked_invalid(r["rho"]), norm=norm, extent=[X[0], X[-1], Y[-1], Y[0]])
        a.set_aspect("equal")
        a.set_title(f"Panel {Path(s['panel']).stem.split('_p')[-1]}: {s['lo']:g}–{s['hi']:g} Ω·m",
                    fontsize=7)
        a.text(0.02, 0.02, f"d = {s['stem_equiv_diameter_cm']:.1f} cm", transform=a.transAxes, fontsize=7,
               color=INK)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axs, orientation="vertical", fraction=0.025, pad=0.02)
    cb.set_label(RHO)
    save(fig, "fig6_published_panels.png",
         f"Figure 6. Resistivity decoded from the eight PiCUS tomograms printed in Figure 3 of [Divakara et al., "
         f"2026], on one common scale. Panel titles give each tomogram's own scale ends, typed in by hand; d = "
         f"equivalent stem diameter recovered from the image after correcting the journal's unequal x and y "
         f"scaling (x/y = {summ['aspect_distortion'].min():.2f}-{summ['aspect_distortion'].max():.2f}). No model "
         f"files exist, so accuracy cannot be measured. White gaps are pixels that matched no scale colour (printing and "
         f"compression artefacts in the journal figure). The silver fir example is shown in "
         f"results/published/silverfir2021/profile_check.png (check the original figure's licence before reuse).")


def main(argv):
    global DEV_ROOTS, HOLD_ROOTS
    dev_a = [Path(a.split("=", 1)[1]) for a in argv if a.startswith("dev=")]
    hold_a = [Path(a.split("=", 1)[1]) for a in argv if a.startswith("holdout=")]
    DEV_ROOTS, HOLD_ROOTS = dev_a or DEV_ROOTS, hold_a or HOLD_ROOTS
    OUT.mkdir(exist_ok=True)
    dev, hold = per_scan("validation"), per_scan("validation_holdout")
    fig1()
    print("reading model files in place ...")
    c_dev, tr_dev = collect(dev, "results", DEV_ROOTS)
    c_hold, tr_hold = collect(hold, "results_holdout", HOLD_ROOTS)
    print(f"scans with truth found: development {len(tr_dev)}/{len(dev)}, held-out {len(tr_hold)}/{len(hold)}")
    fig2(tr_dev, tr_hold)
    fig3(hold)
    fig4(c_dev, c_hold)
    fig5(dev, hold)
    fig6()
    (OUT / "captions.txt").write_text("\n".join(captions), encoding="utf-8")
    print("written:", OUT / "captions.txt")


if __name__ == "__main__":
    main(sys.argv[1:])
