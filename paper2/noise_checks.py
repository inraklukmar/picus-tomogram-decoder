"""Paper 2, reciprocal-noise checks (reads only paper2/per_survey.csv and paper2/quadrupoles_long.csv).

1. Noise by species. Same Hagalwadi trip (17-21 Aug 2026): sandalwood (16-year, young), rosewood, pongamia.
   The IWST 'test results' scans have no species recorded: listed, never interpreted.
2. What the noise goes with: signal level (median |R| of the survey's readings), stem diameter.
   Spearman within each species; then log10(noise) ~ rosewood + log10(signal) + diameter
   (sandalwood + rosewood), to see whether species still matters once signal level is accounted for.
3. Do the noisy readings carry the misfit? Per reading: |reciprocal difference| vs |residual| of Test B,
   Spearman within each survey (surveys with >= 20 reciprocal pairs), median per species.
4. Noise-weighted misfit: misfit SD / reciprocal noise per survey, Tests B, C, D; and the image-only
   extra loss (D - B) in units of the survey's own noise.

numpy + pandas + matplotlib only. p-values use the normal approximation (n >= 25 in every test reported).
Writes: noise_by_survey.csv, noise_stats.txt, fig6_reciprocal_noise.png (to paper2/ unless out= is given).

Usage (from the repository folder, after paper2/run_voltages.py):
    python paper2/noise_checks.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
OUT = Path(ARGS.get("out", P))
OUT.mkdir(parents=True, exist_ok=True)
NOISY_R = 0.76            # Test B log r below this = the 5 noisy surveys excluded from Paper 2's paired stats
SPECIES = {"16yr": "sandalwood", "young": "sandalwood", "rose": "rosewood", "pong": "pongamia",
           "iwst": "not recorded"}
SET_LABEL = {"16yr": "Sandalwood,\n16-year", "young": "Sandalwood,\nyoung", "rose": "Rosewood",
             "pong": "Pongamia", "iwst": "IWST,\nspecies\nnot recorded"}
pct = lambda v: (10 ** np.asarray(v, float) - 1) * 100          # noqa: E731  log10 noise -> per cent
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def p_norm(z):
    return math.erfc(abs(z) / math.sqrt(2))


def spearman(x, y):
    x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, n
    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
    return r, p_norm(r * math.sqrt(n - 1)), n


def mannwhitney(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    n1, n2 = len(a), len(b)
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    z = (u - n1 * n2 / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return u, z, p_norm(z), 1 - u / (n1 * n2)      # AUC = P(b > a)


def ols(X, y, names):
    X = np.c_[np.ones(len(y)), X]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    return [(n, b, s, p_norm(b / s)) for n, b, s in zip(["intercept"] + names, beta, se)], r2


df = pd.read_csv(P / "per_survey.csv")
q = pd.read_csv(P / "quadrupoles_long.csv")
df["species"] = df.cohort.map(SPECIES)
df["noisy"] = df.B_log_r < NOISY_R
sig = q.assign(absR=q.R_meas.abs()).groupby("survey").absR.median().rename("signal_ohm")
df = df.merge(sig, left_on="survey", right_index=True, how="left")
df["noise_pct"] = pct(df.meas_reciprocal_noise)

# ---------------- 1. noise by species
say("1. RECIPROCAL NOISE OF ONE READING, by set (median, IQR; % = 10^noise - 1)")
for coh in ("16yr", "young", "rose", "pong", "iwst"):
    g = df[df.cohort == coh]
    if len(g):
        qs = pct(g.meas_reciprocal_noise.quantile([0.25, 0.5, 0.75]))
        say(f"  {coh:6s} {SPECIES[coh]:13s} n {len(g):3d}  median {qs[1]:5.1f}%  IQR {qs[0]:.1f}-{qs[2]:.1f}%  "
            f">10%: {int((g.noise_pct > 10).sum())}")
sw = df[df.species == "sandalwood"].meas_reciprocal_noise
rw = df[df.species == "rosewood"].meas_reciprocal_noise
u, z, p, auc = mannwhitney(sw, rw)
say(f"  Same trip, sandalwood vs rosewood: Mann-Whitney U {u:.1f}, z {z:.2f}, p {p:.1e}, "
    f"AUC {auc:.3f} (chance a rosewood scan is noisier)")

# ---------------- 2. what the noise goes with
say("\n2. NOISE vs SIGNAL LEVEL and STEM DIAMETER (Spearman, within species)")
for spc in ("sandalwood", "rosewood"):
    g = df[df.species == spc]
    for col, lab in (("signal_ohm", "median |R| (signal)"), ("diam_cm", "stem diameter")):
        r, pp, n = spearman(g[col], g.meas_reciprocal_noise)
        say(f"  {spc:10s} noise vs {lab:20s} rho {r:+.2f}  p {pp:.2g}  n {n}")
for spc in ("sandalwood", "rosewood"):
    g = df[df.species == spc]
    say(f"  {spc:10s} median signal {g.signal_ohm.median():.1f} ohm (IQR {g.signal_ohm.quantile(.25):.1f}-"
        f"{g.signal_ohm.quantile(.75):.1f}), diameter {g.diam_cm.median():.1f} cm")
h = df[df.species.isin(["sandalwood", "rosewood"])].dropna(subset=["signal_ohm", "diam_cm"])
h = h[h.meas_reciprocal_noise > 0]
coef, r2 = ols(np.c_[(h.species == "rosewood").astype(float), np.log10(h.signal_ohm), h.diam_cm],
               np.log10(h.meas_reciprocal_noise), ["rosewood", "log10 signal", "diameter cm"])
say(f"  log10(noise) ~ rosewood + log10(signal) + diameter, n {len(h)}, R2 {r2:.2f}")
for n, b, s, pp in coef:
    say(f"    {n:14s} {b:+.3f} (SE {s:.3f}) p {pp:.2g}")
say(f"    -> rosewood multiplies the noise by {10 ** coef[1][1]:.1f}x at equal signal level and diameter")

# ---------------- 3. noisy readings vs misfit, within surveys
say("\n3. DO THE NOISY READINGS CARRY THE MISFIT? (per reading, within each survey)")
rows = []
for sv, g in q.groupby("survey"):
    g = g.reset_index(drop=True)
    Rm, Rb = g.R_meas.abs().to_numpy(), g.R_B.abs().to_numpy()
    ok = (Rm > 0) & (Rb > 0)
    res = np.full(len(g), np.nan)
    res[ok] = np.log10(Rm[ok] / Rb[ok])
    res -= np.nanmedian(res)
    key = {(a, b, m, n): i for i, (a, b, m, n) in enumerate(zip(g.A, g.B, g.M, g.N))}
    dd, rr = [], []
    for (a, b, m, n), i in key.items():
        j = key.get((m, n, a, b), key.get((n, m, b, a)))
        if j is not None and i < j and Rm[i] > 0 and Rm[j] > 0 and np.isfinite(res[i]) and np.isfinite(res[j]):
            dd.append(abs(np.log10(Rm[i] / Rm[j])))
            rr.append((abs(res[i]) + abs(res[j])) / 2)
    if len(dd) >= 20:
        r, _, n = spearman(dd, rr)
        rows.append((sv, r, n))
w = pd.DataFrame(rows, columns=["survey", "rho_recipdiff_vs_misfit", "n_pairs"])
df = df.merge(w[["survey", "rho_recipdiff_vs_misfit"]], on="survey", how="left")
for spc in ("sandalwood", "rosewood"):
    v = df[(df.species == spc) & ~df.noisy].rho_recipdiff_vs_misfit.dropna()
    say(f"  {spc:10s} median within-survey rho {v.median():+.2f} (IQR {v.quantile(.25):+.2f} to "
        f"{v.quantile(.75):+.2f}), {int((v > 0).sum())}/{len(v)} surveys positive")

# ---------------- 4. noise-weighted misfit
say("\n4. MISFIT IN UNITS OF THE SURVEY'S OWN READING NOISE (clean surveys; median, IQR)")
for t in ("B", "C", "D"):
    df[f"{t}_misfit_over_noise"] = df[f"{t}_resid_sd"] / df.meas_reciprocal_noise
df["D_minus_B_over_noise"] = (df.D_resid_sd - df.B_resid_sd) / df.meas_reciprocal_noise
for spc in ("sandalwood", "rosewood", "not recorded"):
    g = df[(df.species == spc) & ~df.noisy]
    if not len(g):
        continue
    parts = [f"{t} {g[f'{t}_misfit_over_noise'].median():5.1f}x" for t in ("B", "C", "D")]
    e = g.D_minus_B_over_noise.dropna()
    say(f"  {spc:12s} n {len(g):3d}  " + "  ".join(parts) +
        f"  | image-only extra loss D-B: {e.median():+.2f} x noise (IQR {e.quantile(.25):+.2f} to {e.quantile(.75):+.2f})")
say("  (> 1x: the model misses the data by more than the readings scatter.)")

df.drop(columns=["noisy"]).to_csv(OUT / "noise_by_survey.csv", index=False)
(OUT / "noise_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------- figure 6
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})
COL = {"sandalwood": "#1f5fa8", "rosewood": "#d9822b", "pongamia": "#555555", "not recorded": "#b0b0b0"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.32, "width_ratios": [1.25, 1]})
rng = np.random.default_rng(1)
order = ["16yr", "young", "rose", "pong", "iwst"]
TICK = {"16yr": "Sandal-\nwood,\n16-year", "young": "Sandal-\nwood,\nyoung", "rose": "Rose-\nwood",
        "pong": "Pon-\ngamia", "iwst": "IWST,\nspecies\nunknown"}
for i, coh in enumerate(order):
    v = df[df.cohort == coh].noise_pct.clip(lower=0.05)
    c = COL[SPECIES[coh]]
    a1.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=7, lw=0, alpha=0.7, color=c, zorder=2)
    if len(v) > 2:
        a1.plot([i - 0.28, i + 0.28], [v.median()] * 2, color="#222222", lw=1.4, zorder=3)
a1.set_yscale("log")
a1.set_ylim(0.1, 400)
a1.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
a1.set_xticks(range(len(order)), [f"{TICK[c]}\nn {int((df.cohort == c).sum())}" for c in order])
a1.set_xlim(-0.6, len(order) - 0.4)
a1.set_ylabel("Reciprocal noise of one reading (%)")
a1.set_title("Same trip: rosewood ~10x noisier")
a1.axvspan(-0.5, 3.5, color="#f2f2f2", zorder=0, lw=0)
a1.text(1.5, 0.13, "Hagalwadi trip, 17-21 Aug", ha="center", va="bottom", fontsize=7, color="#555555")
for spc in ("sandalwood", "rosewood", "not recorded"):
    g = df[df.species == spc]
    a2.scatter(g.signal_ohm, g.noise_pct.clip(lower=0.05), s=7, lw=0, alpha=0.7, color=COL[spc],
               label=spc if spc != "not recorded" else "IWST, species unknown")
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_ylim(0.1, 400)
a2.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
a2.set_xticks([10, 30, 100], ["10", "30", "100"])
a2.set_xlabel("Signal level, median |R| of the survey (\u03a9)")
a2.set_ylabel("Reciprocal noise (%)")
a2.set_title("Noise against signal level")
a2.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.2)
fig.text(0.075, 0.97, "a", fontsize=9, fontweight="bold")
fig.text(0.545, 0.97, "b", fontsize=9, fontweight="bold")
fig.savefig(OUT / "fig6_reciprocal_noise.png")
plt.close(fig)
print("written:", OUT / "noise_by_survey.csv", OUT / "noise_stats.txt", OUT / "fig6_reciprocal_noise.png")
