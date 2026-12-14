"""Paper 2 figures 1-4, drawn from the outputs of paper2/run_voltages.py (per_survey.csv, quadrupoles_long.csv,
by_separation.csv). Writes fig1..fig4 PNG files into paper2/. Reads and writes no model or Excel files.

Usage (from the repository folder, after paper2/run_voltages.py):
    python paper2/make_figures_p2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
d = pd.read_csv(P / "per_survey.csv")
q = pd.read_csv(P / "quadrupoles_long.csv")
sep = pd.read_csv(P / "by_separation.csv")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "xtick.direction": "out", "ytick.direction": "out"})
GREY, LIGHT, MID, BLUE, ORANGE, INK = "#8c8c8c", "#cfcfcf", "#5f5f5f", "#1f5fa8", "#d9822b", "#222222"
noisy = set(d.loc[d.B_log_r < 0.76, "survey"])
clean = d[~d.survey.isin(noisy)]
qc = q[~q.survey.isin(noisy)]
SETS = {"16yr": "16-year sandalwood", "young": "young sandalwood", "iwst": "IWST campus", "rose": "rosewood", "pong": "pongamia"}
SETC = {"16yr": "#1f5fa8", "young": "#7fa7d6", "iwst": "#d9822b", "rose": "#9b4f96", "pong": "#3a8a5c"}

# Figure 1: measured vs predicted R, model file and image-only model (clean scans; 1:1 line)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
lim = (1.5, 2000)
for ax, col, met, title, let in [(axs[0], "R_B", "B_log_r", "Instrument's model file", "a"),
                                 (axs[1], "R_D", "D_log_r", "Model from the image alone", "b")]:
    m = (qc[col].abs() > 0) & qc[col].notna()
    ax.hexbin(qc.loc[m, col].abs(), qc.loc[m, "R_meas"].abs(), xscale="log", yscale="log", gridsize=55, bins="log",
              cmap="Greys", mincnt=1, linewidths=0, extent=(np.log10(lim[0]), np.log10(lim[1]), np.log10(lim[0]), np.log10(lim[1])))
    ax.plot(lim, lim, color=BLUE, lw=0.9)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.text(0.04, 0.96, f"median r = {clean[met].median():.3f}\n{len(clean)} scans, {int(m.sum()):,} readings".replace(",", " "),
            transform=ax.transAxes, va="top", fontsize=7, color=INK)
    ax.set_title(title)
    ax.set_xlabel("Predicted R = V/I (Ω)")
    ax.text(-0.14, 1.04, let, transform=ax.transAxes, fontsize=9, fontweight="bold")
axs[0].set_ylabel("Measured R = V/I (Ω)")
fig.savefig(P / "fig1_measured_vs_predicted.png")
plt.close(fig)

# Figure 2: per-scan log correlation, model file vs image-only model (open points: the 5 noisy scans)
fig, ax = plt.subplots(figsize=(3.5, 3.2))
for k, lab in SETS.items():
    g = d[d.cohort == k]
    ok = ~g.survey.isin(noisy)
    ax.scatter(g.loc[ok, "B_log_r"], g.loc[ok, "D_log_r"], s=12, color=SETC[k], lw=0, alpha=0.85, label=f"{lab} ({len(g)})")
    ax.scatter(g.loc[~ok, "B_log_r"], g.loc[~ok, "D_log_r"], s=14, facecolor="none", edgecolor=SETC[k], lw=0.8)
lo = min(d.B_log_r.min(), d.D_log_r.min()) - 0.02
ax.plot([lo, 1], [lo, 1], color=INK, lw=0.7, ls="--")
ax.set_xlim(lo, 1.005)
ax.set_ylim(lo, 1.005)
ax.set_xlabel("Log correlation with measured R,\ninstrument's model file")
ax.set_ylabel("Log correlation with measured R,\nmodel from the image alone")
ax.set_title(f"Image-only model better on {int((clean.D_log_r > clean.B_log_r).sum())} of {len(clean)} scans")
ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.2)
fig.savefig(P / "fig2_per_scan_correlation.png")
plt.close(fig)

# Figure 3: error budget, per-scan misfit of the four models with reading noise from reciprocal pairs
fig, ax = plt.subplots(figsize=(3.5, 2.9))
cols = ["B_resid_sd", "clip_resid_sd", "C_resid_sd", "D_resid_sd"]
labs = ["Model\nfile", "Clipped\nmodel file", "Image\nvalues", "Image\nonly"]
colr = [GREY, GREY, GREY, BLUE]
rng = np.random.default_rng(1)
for i, (c, cc) in enumerate(zip(cols, colr), 1):
    v = clean[c].dropna().values
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=4, color=cc, alpha=0.35, lw=0, zorder=1)
    ax.boxplot([v], positions=[i], widths=0.45, showfliers=False, medianprops=dict(color=cc if cc == BLUE else INK, lw=1.4),
               boxprops=dict(lw=0.8), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
ax.set_yscale("log")
ax.set_xlim(0.5, 5.35)
r1 = d[d.cohort.isin(["16yr", "young"])].meas_reciprocal_noise.median()
r2 = d[d.cohort == "rose"].meas_reciprocal_noise.median()
for r in (r1, r2):
    ax.axhline(r, xmax=0.8, color=ORANGE, lw=0.8, ls="--")
ax.text(4.45, r1, "reading noise,\nsandalwood", ha="left", va="center", fontsize=7, color=ORANGE)
ax.text(4.45, r2, "reading noise,\nrosewood", ha="left", va="center", fontsize=7, color=ORANGE)
ax.set_xticks(range(1, 5), labs)
ax.set_ylabel("Misfit, SD of log10(measured / predicted R)")
ax.set_yticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
ax.set_title("The image adds little to the model's own misfit")
fig.savefig(P / "fig3_error_budget.png")
plt.close(fig)

# Figure 4: misfit by dipole separation for the four models
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for name, lab, col, lw in (("B", "model file", MID, 1.0), ("clip", "clipped model file", LIGHT, 1.0),
                           ("C", "image values", GREY, 1.0), ("D", "image only", BLUE, 1.6)):
    g = sep[sep.test == name]
    ax.plot(g.separation, g.resid_sd, marker="o", ms=3, lw=lw, color=col)
    ax.text(5.12, g.resid_sd.iloc[-1], lab, va="center", fontsize=7, color=col if name != "clip" else GREY)
ax.set_xticks(range(1, 6))
ax.set_xlim(0.8, 6.6)
ax.set_xlabel("Dipole separation (electrode steps)")
ax.set_ylabel("Misfit, SD of log10(meas./pred. R)")
ax.set_title("Misfit is largest next to the electrodes")
fig.savefig(P / "fig4_misfit_by_separation.png")
plt.close(fig)
print("figures written to", P)
