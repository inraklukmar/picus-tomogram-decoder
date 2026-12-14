"""Paper 2: can a model decoded from a PiCUS image alone reproduce the measured voltages?

Per survey (12-electrode PiCUS scans with .model, measured quadrupoles and a decoded image):
  Test B   PiCUS .model resistivities          -> 2.5-D forward -> R = V/I, compared with measured
  Test C   image-decoded resistivities          -> same forward  -> R, compared with measured
  Control  .model resistivities clipped to the  -> same forward  -> R  (cost of clipping alone)
           colour-scale ends rho_(t+1)..rho_(n-t)
  Test D   image only: mesh built from the stem outline decoded from the image, electrodes where the
           image shows them, resistivities decoded from the image -> same 2.5-D solver -> R
Yardstick: reciprocal error of the measurements themselves, R(A,B,M,N) vs R(M,N,A,B), which the
           physics says must be equal; their scatter is the measurement noise.
Breakdown: misfit by dipole separation, and paired Wilcoxon tests across surveys.
All three use the PiCUS mesh from the .model file and the same electrodes
(electrode 1 at 90 deg, counter-clockwise in .model coordinates).

Reads in place (never copies): the .model and .xlsx files under the scan folder (data=...), the forward solver
and loader in paper2/forward/, and Paper 1's decoded rasters (results/, results_holdout/).
Writes only: paper2/surveys.csv, per_survey.csv, summary.csv, quadrupoles_long.csv (computed R only)
by_separation.csv, stats.txt and four PNG figures. No model or Excel files.

Usage (from the repository folder, after decoding the images with run_all.py):
    python paper2/run_voltages.py data="<scan folder>"
    python paper2/run_voltages.py data="<scan folder>" limit=5      (limit: quick test)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "paper2"
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
HAG = Path(ARGS.get("data", ARGS.get("hagalwadi", HERE / "data" / "scans")))   # root of the scan folders
LIMIT = int(ARGS.get("limit", 0))

sys.path.insert(0, str(OUT / "forward"))
sys.path.insert(0, str(HERE))
import ert_data                                   # noqa: E402  (paper2/forward: scan loader)
import fem2d                                      # noqa: E402  (paper2/forward: 2.5-D FEM solver)
from validation.evaluate_truth import scan_id, trim_count   # noqa: E402  (Paper 1, frozen)

NK = 32                     # wavenumbers of the 2.5-D solver (as in the Sep 2026 validation)
START_DEG, CLOCKWISE = 90.0, False


def decoded_dirs():
    out = {}
    for res in ("results", "results_holdout"):
        d = HERE / res
        if d.exists():
            for p in sorted(d.iterdir()):
                if (p / "raster.npz").exists():
                    out.setdefault(scan_id(p.name), p)
    return out


def sample_raster(rdir, cen_cm):
    """Decoded raster at points (cm), as Paper 1's evaluator; rim gaps -> nearest valid point."""
    r = np.load(rdir / "raster.npz")
    X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
    v = rho[np.argmin(np.abs(Y[:, None] - cen_cm[None, :, 1]), 0), np.argmin(np.abs(X[:, None] - cen_cm[None, :, 0]), 0)]
    bad = ~np.isfinite(v) | (v <= 0)
    if bad.any() and (~bad).any():
        good = np.where(~bad)[0]
        d2 = ((cen_cm[bad][:, None, :] - cen_cm[good][None, :, :]) ** 2).sum(-1)
        v[bad] = v[good[np.argmin(d2, 1)]]
    return v, int(bad.sum())


def decoded_rho(rdir, mesh):
    return sample_raster(rdir, mesh.centroid * 100)


def image_mesh(rdir, n_boundary=48):
    """Mesh from the image alone: Paper 1's decoded stem outline and electrode positions (cm).
    Boundary: n_boundary points evenly spaced along the outline, the nearest one to each electrode moved
    onto that electrode's foot on the outline. Interior: hexagonal points at the boundary spacing.
    Returns verts (m), tris, electrode node indices (in electrode-number order), equivalent radius (m)."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import Delaunay
    o = pd.read_csv(rdir / "outline_cm.csv")[["x_cm", "y_cm"]].to_numpy()
    if np.allclose(o[0], o[-1]):
        o = o[:-1]
    e = pd.read_csv(rdir / "electrodes.csv").sort_values("electrode")[["x_cm", "y_cm"]].to_numpy()
    if len(e) != 12:
        return None
    seg = np.r_[np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1)]
    sacc = np.r_[0, np.cumsum(seg)]
    per = sacc[-1]
    oc = np.vstack([o, o[:1]])
    at = lambda sv: np.c_[np.interp(sv % per, sacc, oc[:, 0]), np.interp(sv % per, sacc, oc[:, 1])]   # noqa: E731
    sb = np.linspace(0, per, n_boundary, endpoint=False)
    s_e = sacc[np.argmin(((o[:, None, :] - e[None]) ** 2).sum(-1), 0)]      # electrode feet on the outline
    e_idx = []
    for se in s_e:
        dist = np.abs((sb - se + per / 2) % per - per / 2)
        dist[e_idx] = np.inf
        j = int(np.argmin(dist))
        sb[j] = se
        e_idx.append(j)
    bpts = at(sb)
    h = per / n_boundary
    xs = np.arange(o[:, 0].min(), o[:, 0].max() + h, h)
    ys = np.arange(o[:, 1].min(), o[:, 1].max() + h, h * np.sqrt(3) / 2)
    gx, gy = np.meshgrid(xs, ys)
    gx = gx + (np.arange(len(ys))[:, None] % 2) * h / 2
    g = np.c_[gx.ravel(), gy.ravel()]
    path = MPath(bpts)
    g = g[path.contains_points(g)]
    g = g[np.min(((g[:, None, :] - bpts[None]) ** 2).sum(-1), 1) > (0.6 * h) ** 2]
    pts = np.vstack([bpts, g])
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(1)
    p = pts[tri]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    keep = path.contains_points(cen) & (area > 1e-6 * h * h)
    tri = tri[keep]
    used = np.unique(tri)
    remap = -np.ones(len(pts), int)
    remap[used] = np.arange(len(used))
    pts, tri = pts[used], remap[tri]
    enodes = remap[np.array(e_idx)]
    area_m2 = area[keep].sum() / 1e4
    return pts / 100.0, tri, enodes, float(np.sqrt(area_m2 / np.pi))


def reciprocity(log, R):
    """Pairs (A,B,M,N) and (M,N,A,B) in the log; returns SD of log10(R/R_reciprocal) / sqrt(2)
    (the noise of one measurement) and the number of pairs."""
    R = np.abs(np.asarray(R, float))
    key = {(a, b, m, n): i for i, (a, b, m, n) in enumerate(zip(log.A, log.B, log.M, log.N))}
    d = []
    for (a, b, m, n), i in key.items():
        j = key.get((m, n, a, b), key.get((n, m, b, a)))
        if j is not None and i < j and R[i] > 0 and R[j] > 0:
            d.append(np.log10(R[i] / R[j]))
    d = np.array(d)
    return (round(float(d.std(ddof=0) / np.sqrt(2)), 4) if len(d) > 2 else np.nan), len(d)


def separation(A, B, M, N, n_elec=12):
    """Dipole separation in electrode steps between the current and potential dipoles (wrap-around)."""
    return np.minimum((M - B) % n_elec, (A - N) % n_elec)


def metrics(Rm, Rp):
    """PiCUS logs |V| (all measured values are positive), so magnitudes are compared."""
    Rm, Rp = np.abs(Rm), np.abs(Rp)
    ok = (Rm > 0) & (Rp > 0) & np.isfinite(Rm) & np.isfinite(Rp)
    lm, lp = np.log10(Rm[ok]), np.log10(Rp[ok])
    ratio = float(np.median(Rm[ok] / Rp[ok]))
    res = lm - lp - np.log10(ratio)
    return dict(n_quad=int(ok.sum()), log_r=round(float(np.corrcoef(lm, lp)[0, 1]), 4), ratio=round(ratio, 4),
                resid_sd=round(float(res.std()), 4))


def main():
    OUT.mkdir(exist_ok=True)
    dec = decoded_dirs()
    surveys = [s for s in ert_data.build_index(str(HAG)) if s.usable]
    rows = []
    for s in surveys:
        sid = Path(s.path).stem
        rows.append(dict(survey=sid, cohort=s.cohort, tree=s.tree, n_tri=s.n_tri, diam_cm=s.diam_cm,
                         decoded=sid in dec, flags=";".join(s.flags)))
    idx = pd.DataFrame(rows)
    idx.to_csv(OUT / "surveys.csv", index=False)
    todo = [s for s in surveys if Path(s.path).stem in dec]
    print(f"usable 12-electrode surveys: {len(surveys)}; with a decoded image: {len(todo)}")
    if LIMIT:
        todo = todo[:LIMIT]

    per, quads = [], []
    for i, s in enumerate(todo, 1):
        sid = Path(s.path).stem
        mesh, log = s.load_model(), s.load_log()
        verts, tris = mesh.vertices
        enodes = fem2d.electrode_nodes(verts, tris, mesh.centre, 12, START_DEG, CLOCKWISE)
        rho_true = mesh.rho
        srt = np.sort(rho_true)
        k = trim_count(len(srt))
        lo, hi = srt[k], srt[len(srt) - 1 - k]
        rho_img, n_fill = decoded_rho(dec[sid], mesh)
        fwd = {name: fem2d.forward_R_25d(verts, tris, 1.0 / rho, log, enodes, mesh.radius, nk=NK)
               for name, rho in (("B", rho_true), ("C", rho_img), ("clip", np.clip(rho_true, lo, hi)))}
        im = image_mesh(dec[sid])
        if im is not None:
            iv, it, ien, irad = im
            rho_d, _ = sample_raster(dec[sid], iv[it].mean(1) * 100)
            fwd["D"] = fem2d.forward_R_25d(iv, it, 1.0 / rho_d, log, ien, irad, nk=NK)
        else:
            fwd["D"] = np.full(len(log.A), np.nan)
        Rm = log.R
        rec_noise, n_rec = reciprocity(log, Rm)
        row = dict(survey=sid, cohort=s.cohort, tree=s.tree, n_tri=len(rho_true), diam_cm=s.diam_cm,
                   scale_lo=round(float(lo), 2), scale_hi=round(float(hi), 2), cells_filled_rim=n_fill,
                   cell_log_r_C_vs_true=round(float(np.corrcoef(np.log10(rho_img), np.log10(rho_true))[0, 1]), 4),
                   D_mesh_nodes=(len(im[0]) if im else 0), D_diam_cm=(round(200 * im[3] * 100 / 100, 1) if im else np.nan),
                   meas_reciprocal_noise=rec_noise, n_reciprocal_pairs=n_rec,
                   B_reciprocal_noise=reciprocity(log, fwd["B"])[0])
        for name, Rp in fwd.items():
            if np.isfinite(Rp).all():
                for kk, vv in metrics(Rm, Rp).items():
                    row[f"{name}_{kk}"] = vv
        m = metrics(fwd["B"], fwd["C"])
        row["C_vs_B_log_r"], row["C_vs_B_ratio"], row["C_vs_B_resid_sd"] = m["log_r"], m["ratio"], m["resid_sd"]
        if np.isfinite(fwd["D"]).all():
            m = metrics(fwd["C"], fwd["D"])
            row["D_vs_C_log_r"], row["D_vs_C_ratio"], row["D_vs_C_resid_sd"] = m["log_r"], m["ratio"], m["resid_sd"]
        per.append(row)
        quads.append(pd.DataFrame(dict(survey=sid, cohort=s.cohort, A=log.A, B=log.B, M=log.M, N=log.N,
                                       R_meas=Rm, R_B=fwd["B"], R_C=fwd["C"], R_clip=fwd["clip"], R_D=fwd["D"])))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} done")

    df = pd.DataFrame(per)
    df.to_csv(OUT / "per_survey.csv", index=False)
    q = pd.concat(quads, ignore_index=True)
    q.to_csv(OUT / "quadrupoles_long.csv", index=False)

    cols = [c for c in df.columns if c.split("_", 1)[0] in ("B", "C", "clip", "D")
            and not c.endswith("n_quad") and "_vs_" not in c and c not in ("D_mesh_nodes", "D_diam_cm", "B_reciprocal_noise")]
    cols += [c for c in df.columns if "_vs_" in c] + ["cell_log_r_C_vs_true", "meas_reciprocal_noise", "B_reciprocal_noise"]
    summ = pd.concat([df.groupby("cohort")[cols].median(), df[cols].median().to_frame("all").T])
    summ.insert(0, "surveys", list(df.groupby("cohort").size()) + [len(df)])
    summ.round(4).to_csv(OUT / "summary.csv")
    print(summ[["surveys", "B_log_r", "C_log_r", "D_log_r", "clip_log_r", "C_vs_B_log_r", "D_vs_C_log_r"]].round(3).to_string())
    print(summ[["B_resid_sd", "C_resid_sd", "D_resid_sd", "C_vs_B_resid_sd", "D_vs_C_resid_sd", "meas_reciprocal_noise"]].round(4).to_string())
    noisy = df[df["B_log_r"] < 0.76]["survey"].tolist()
    print(f"noisy surveys (Test B log r < 0.76): {len(noisy)} {noisy}")
    breakdown(df, q, noisy)
    figures(df, q)


def breakdown(df, q, noisy):
    """Misfit by dipole separation (clean surveys) and paired tests across surveys."""
    from scipy.stats import wilcoxon
    q = q[~q["survey"].isin(noisy)].copy()
    q["sep"] = separation(q["A"].to_numpy(), q["B"].to_numpy(), q["M"].to_numpy(), q["N"].to_numpy())
    rows = []
    for name in ("B", "clip", "C", "D"):
        col = f"R_{name}"
        g = q[np.isfinite(q[col]) & (q[col] != 0)].copy()
        lr = np.log10(np.abs(g["R_meas"]) / np.abs(g[col]))
        g["res"] = lr - lr.groupby(g["survey"]).transform("median")      # per-survey scale removed
        for sp, gg in g.groupby("sep"):
            rows.append(dict(test=name, separation=int(sp), n_quad=len(gg), resid_sd=round(float(gg["res"].std()), 4),
                             resid_median=round(float(gg["res"].median()), 4)))
    sep = pd.DataFrame(rows)
    sep.to_csv(OUT / "by_separation.csv", index=False)
    print(sep.pivot(index="separation", columns="test", values="resid_sd").round(3).to_string())
    c = df[~df["survey"].isin(noisy)]
    lines = [f"clean surveys: {len(c)} (noisy excluded: {len(noisy)})"]
    for a, b in (("B", "clip"), ("clip", "C"), ("B", "C"), ("C", "D"), ("B", "D")):
        for met in ("log_r", "resid_sd"):
            x, y = c[f"{a}_{met}"], c[f"{b}_{met}"]
            ok = x.notna() & y.notna()
            if ok.sum() > 10:
                st = wilcoxon(x[ok], y[ok])
                lines.append(f"{a} vs {b}, {met}: n={int(ok.sum())}, median diff ({b}-{a}) = {float((y[ok] - x[ok]).median()):+.4f}, "
                             f"Wilcoxon p = {st.pvalue:.2g}")
    rn = c["meas_reciprocal_noise"].median()
    lines.append(f"measurement reciprocal noise (median per survey, log10 SD of one reading): {rn:.4f} = {100 * (10 ** rn - 1):.1f}%")
    lines.append(f"image vs model-file prediction scatter (C_vs_B_resid_sd median): {c['C_vs_B_resid_sd'].median():.4f}")
    lines.append(f"image-only geometry vs PiCUS geometry (D_vs_C_resid_sd median): {c['D_vs_C_resid_sd'].median():.4f}")
    lines.append(f"model file vs measured misfit (B_resid_sd median): {c['B_resid_sd'].median():.4f}")
    lines.append(f"forward model reciprocity check (B_reciprocal_noise median, should be ~0): {c['B_reciprocal_noise'].median():.2e}")
    (OUT / "stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figures(df, q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
    same = lambda a, b: (a != 0) & (b != 0)   # noqa: E731  (magnitudes are plotted)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, col, title in [(axs[0], "R_B", "Test B: model file"), (axs[1], "R_C", "Test C: decoded image")]:
        m = same(q["R_meas"], q[col])
        ax.hexbin(np.abs(q.loc[m, col]), np.abs(q.loc[m, "R_meas"]), xscale="log", yscale="log", gridsize=60,
                  bins="log", cmap="Greys", mincnt=1, linewidths=0)
        lim = [np.abs(q.loc[m, ["R_meas", col]]).min().min(), np.abs(q.loc[m, ["R_meas", col]]).max().max()]
        ax.plot(lim, lim, color="#1f5fa8", lw=0.8)
        ax.set_title(f"{title}  (median r = {df[col[2:] + '_log_r'].median():.3f})", loc="left")
        ax.set_xlabel("Predicted R = V/I (\u03a9)")
    axs[0].set_ylabel("Measured R = V/I (\u03a9)")
    fig.savefig(OUT / "fig_measured_vs_predicted.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for coh, g in df.groupby("cohort"):
        ax.scatter(g["B_log_r"], g["C_log_r"], s=10, lw=0, alpha=0.8, label=f"{coh} ({len(g)})")
    lo = min(df["B_log_r"].min(), df["C_log_r"].min()) - 0.01
    ax.plot([lo, 1], [lo, 1], color="#222222", lw=0.7, ls="--")
    ax.set_xlabel("Log correlation with measured R, Test B")
    ax.set_ylabel("Log correlation with measured R, Test C")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "fig_per_survey_B_vs_C.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    data = [df[c].dropna() for c in ("B_resid_sd", "clip_resid_sd", "C_resid_sd", "D_resid_sd")]
    ax.boxplot(data, widths=0.5, showfliers=True, medianprops=dict(color="#1f5fa8"))
    ax.axhline(df["meas_reciprocal_noise"].median(), color="#d9822b", lw=0.8, ls="--")
    ax.text(4.45, df["meas_reciprocal_noise"].median(), "reciprocal\nnoise", fontsize=7, color="#d9822b", va="bottom", ha="right")
    ax.set_xticks([1, 2, 3, 4], ["Model\nfile", "Model file,\nclipped", "Image\nvalues", "Image\nonly"])
    ax.set_ylabel("SD of log10(measured / predicted R)")
    fig.savefig(OUT / "fig_clipping_control.png")
    plt.close(fig)

    sep = pd.read_csv(OUT / "by_separation.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name, lab, col in (("B", "model file", "#8c8c8c"), ("clip", "clipped", "#cfcfcf"),
                           ("C", "image values", "#1f5fa8"), ("D", "image only", "#d9822b")):
        g = sep[sep["test"] == name]
        ax.plot(g["separation"], g["resid_sd"], marker="o", ms=3, lw=1, color=col, label=lab)
    ax.set_xlabel("Dipole separation (electrode steps)")
    ax.set_ylabel("SD of log10(measured / predicted R)")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "fig_misfit_by_separation.png")
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
