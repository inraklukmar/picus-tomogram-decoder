"""Paper 2, Figure 5: one worked scan, image -> model -> voltages.

  a  the resistivity decoded from the PiCUS image (Paper 1), with the decoded outline and electrodes
  b  the mesh built from the image alone (Test D), electrode nodes marked
  c  measured |R| for all quadrupoles of the scan, with the predictions from the model file (Test B)
     and from the image alone (Test D)

Picks by default a clean 16-year sandalwood scan whose image-only correlation is closest to that set's
median, so the example is typical, not the best. Override with scan=<survey id>.
Reads: paper2/per_survey.csv, paper2/quadrupoles_long.csv, Paper 1's decoded folder for that scan
(results/ or results_holdout/: raster.npz, outline_cm.csv, electrodes.csv). Writes fig5_worked_scan.png only.

Usage (from the repository folder, after paper2/run_voltages.py):
    python paper2/make_fig5_worked_scan.py
    python paper2/make_fig5_worked_scan.py scan=20260818_113641_LT_20260818_170641
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

P = Path(__file__).resolve().parent
ROOT = P.parent
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
OUT = Path(ARGS.get("out", P))
NOISY_R = 0.76
BLUE, GREY, INK = "#1f5fa8", "#9a9a9a", "#222222"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})

df = pd.read_csv(P / "per_survey.csv")
q = pd.read_csv(P / "quadrupoles_long.csv")
if "scan" in ARGS:
    row = df[df.survey == ARGS["scan"]].iloc[0]
else:
    g = df[(df.cohort == "16yr") & (df.B_log_r >= NOISY_R)].copy()
    g["gap"] = (g.D_log_r - g.D_log_r.median()).abs()
    row = g.sort_values("gap").iloc[0]
sv = row.survey
print(f"scan {sv} ({row.tree}), diameter {row.diam_cm} cm, log r: model file {row.B_log_r:.3f}, "
      f"image only {row.D_log_r:.3f}, reading noise {(10 ** row.meas_reciprocal_noise - 1) * 100:.1f}%")

rdir = None
for res in ("results", "results_holdout"):
    for p in sorted((ROOT / res).glob(sv[:15] + "*")):
        if (p / "raster.npz").exists():
            rdir = p
            break
    if rdir:
        break
if rdir is None:
    sys.exit(f"no decoded folder for {sv} under results/ or results_holdout/")

r = np.load(rdir / "raster.npz")
X, Y, rho = r["x_cm"], r["y_cm"], np.where(r["rho"] > 0, r["rho"], np.nan)
o = pd.read_csv(rdir / "outline_cm.csv")[["x_cm", "y_cm"]].to_numpy()
e = pd.read_csv(rdir / "electrodes.csv").sort_values("electrode")
mesh = None
try:                                    # the exact mesh Test D used (needs scipy and paper2/forward)
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(P))
    from run_voltages import image_mesh
    mesh = image_mesh(rdir)
except Exception as ex:                 # noqa: BLE001
    print("mesh not drawn:", ex)

fig = plt.figure(figsize=(7.2, 2.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.7], wspace=0.45)
a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))

im = a1.pcolormesh(X, Y, rho, cmap="viridis", norm=LogNorm(np.nanmin(rho), np.nanmax(rho)), shading="auto",
                   rasterized=True)
a1.plot(*np.vstack([o, o[:1]]).T, color=INK, lw=0.8)
a1.scatter(e.x_cm, e.y_cm, s=10, color="white", edgecolor=INK, lw=0.6, zorder=3)
for _, rr in e.iterrows():
    if rr.electrode in (1, 4, 7, 10):
        c = np.array([rr.x_cm, rr.y_cm]) - o.mean(0)
        t = np.array([rr.x_cm, rr.y_cm]) + 0.13 * c
        a1.text(*t, str(int(rr.electrode)), ha="center", va="center", fontsize=7)
cb = fig.colorbar(im, ax=a1, orientation="horizontal", fraction=0.06, pad=0.04, aspect=18)
cb.set_label("Resistivity (Ω·m)")
a1.set_title("Decoded from the image")

if mesh is not None:
    v, tri, en, _ = mesh
    a2.triplot(v[:, 0] * 100, v[:, 1] * 100, tri, color=GREY, lw=0.4)
    a2.scatter(v[en, 0] * 100, v[en, 1] * 100, s=10, color=BLUE, zorder=3)
    a2.set_title(f"Image-only mesh ({len(v)} nodes)")
else:
    a2.plot(*np.vstack([o, o[:1]]).T, color=INK, lw=0.8)
    a2.scatter(e.x_cm, e.y_cm, s=10, color=BLUE)
    a2.set_title("Image-only outline")
for ax in (a1, a2):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
w = o[:, 0].max() - o[:, 0].min()
a2.plot([o[:, 0].min(), o[:, 0].min() + 5], [o[:, 1].min() - 0.08 * w] * 2, color=INK, lw=1.2)
a2.text(o[:, 0].min() + 2.5, o[:, 1].min() - 0.11 * w, "5 cm", ha="center", va="top", fontsize=7)

g = q[q.survey == sv].copy()
for c in ("R_meas", "R_B", "R_D"):
    g[c] = g[c].abs()
g = g.sort_values("R_meas").reset_index(drop=True)
k = np.arange(1, len(g) + 1)
fb = np.median(g.R_meas / g.R_B)
fd = np.median(g.R_meas / g.R_D)
a3.plot(k, g.R_meas, "o", ms=3, mfc="none", mec=INK, mew=0.7, label="measured", zorder=3)
a3.plot(k, g.R_B * fb, "-", color=GREY, lw=1.0, label=f"model file (r = {row.B_log_r:.3f})")
a3.plot(k, g.R_D * fd, "-", color=BLUE, lw=1.2, label=f"image only (r = {row.D_log_r:.3f})")
a3.set_yscale("log")
lo, hi = g.R_meas.min(), g.R_meas.max()
tk = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo * 0.7 <= t <= hi * 1.4]
a3.set_yticks(tk, [str(t) for t in tk])
a3.minorticks_off()
a3.set_xlabel("Quadrupole, ordered by measured R")
a3.set_ylabel("|R| = |V| / I (Ω)")
a3.set_title("Measured and predicted readings")
a3.legend(loc="upper left")
fig.text(0.1, 0.98, "a", fontsize=9, fontweight="bold")
fig.text(0.345, 0.98, "b", fontsize=9, fontweight="bold")
fig.text(0.565, 0.98, "c", fontsize=9, fontweight="bold")
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig5_worked_scan.png")
plt.close(fig)
print("written:", OUT / "fig5_worked_scan.png",
      "| predictions scaled by their median ratio, as in the metrics (model file x%.3f, image only x%.3f)" % (fb, fd))
