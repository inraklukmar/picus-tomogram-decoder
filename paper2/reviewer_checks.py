"""Paper 2: verification and robustness analyses added in review (solver benchmark, calibration,
factorial control, electrode and outline sensitivity, electrode offsets, tree-level statistics).

Code only; reads the field data in place and writes result tables to paper2/checks/.
Usage, from the ERT_TomogramReverse folder (after paper2/run_voltages.py has written its outputs):
    python paper2/reviewer_checks.py solver        # analytic benchmark, no field data needed
    python paper2/reviewer_checks.py calibration   # needs paper2/quadrupoles_long.csv
    python paper2/reviewer_checks.py robustness    # Test E, electrode shifts, outline +0.3 cm, electrode offsets
    python paper2/reviewer_checks.py stats         # tree-level tests, cluster bootstrap, all-176 sensitivity
    python paper2/reviewer_checks.py all
Optional: data="<scan folder>" (as for run_voltages.py).
Random seeds: electrode shifts 20261216; cluster bootstrap 7 (2000 resamples of whole trees).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import ive, kve
from scipy.spatial import Delaunay
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
OUT = HERE / "checks"
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
sys.argv = [sys.argv[0]] + [a for a in sys.argv[2:] if "=" in a]   # run_voltages reads key=value args
sys.path.insert(0, str(HERE))
import run_voltages as rv          # noqa: E402  (data index, solver, decoded rasters, metrics)
fem2d = rv.fem2d

# ---------------------------------------------------------------- exact 2.5-D solution for a disc
A_DISC, SIG = 0.06, 1 / 200.0
SEPS = 2 * np.pi * np.arange(1, 12) / 12
# 108 wrap-around dipole-dipole quadrupoles, electrodes 0..11: A=i, B=i+1, M=A+2..A+10, N=M+1 (mod 12)
QA, QB, QM, QN = (np.array(v) for v in zip(*[(i, (i + 1) % 12, (i + j) % 12, (i + j + 1) % 12)
                                            for i in range(12) for j in range(2, 11)]))
EDGES = np.concatenate([[0], np.geomspace(1e-3, 1, 8), np.arange(2, 41, 1), np.arange(45, 301, 5)])


def g_hom(x, M):
    """g_m = I_m(x) / (x I_m'(x)), m = 1..M, by backward recurrence of r_m = I_{m+1}/I_m."""
    r = np.empty(M + 2)
    mm = M + 1
    r[M + 1] = x / (mm + 1 + np.sqrt((mm + 1) ** 2 + x * x))
    for m in range(M, 0, -1):
        r[m] = 1.0 / (2 * (m + 1) / x + r[m + 1])
    m = np.arange(1, M + 1)
    return 1.0 / (x * r[1:M + 1] + m)


def g_layer_correction(x, a, b, s_in, s_out, mmax=300):
    """Change in g_m for a concentric core of radius b and conductivity s_in inside s_out."""
    k = x / a
    out = np.zeros(mmax)
    for m in range(1, mmax + 1):
        Ib, Ia = ive(m, k * b), ive(m, k * a)
        if Ib == 0 or Ia == 0 or not np.isfinite(Ib):
            break
        Ibp = 0.5 * (ive(m - 1, k * b) + ive(m + 1, k * b)); Iap = 0.5 * (ive(m - 1, k * a) + ive(m + 1, k * a))
        Kb, Ka = kve(m, k * b), kve(m, k * a)
        Kbp = -0.5 * (kve(m - 1, k * b) + kve(m + 1, k * b)); Kap = -0.5 * (kve(m - 1, k * a) + kve(m + 1, k * a))
        ct = (s_in - s_out) * Ibp / (s_out * Kbp - s_in * Kb * Ibp / Ib)
        q = ct * np.exp(-2 * k * (a - b))
        g_l = (Ia + q * Ka) / (x * (Iap + q * Kap))
        g_h = Ia / (x * Iap)
        out[m - 1] = g_l - g_h
        if abs(out[m - 1]) < 1e-16 * abs(g_h):
            break
    return out


def vt_surface(phi, x, sigma, layer=None):
    """Surface potential (m = 0 term removed; it cancels in quadrupoles) of a unit line source, per unit k."""
    M = int(max(400, 60 * x))
    g = g_hom(x, M)
    m = np.arange(1, M + 1)
    if layer is not None:
        corr = layer(x); g[:len(corr)] += corr
    s = np.sum(2 * np.cos(np.outer(phi, m)) * (g - 1.0 / m), axis=1) - 2 * np.log(np.abs(2 * np.sin(phi / 2)))
    return s / (2 * np.pi * sigma)


def integrand(x, sigma, layer=None):
    T = vt_surface(SEPS, x, sigma, layer)
    V = lambda s_, o_: T[(o_ - s_) % 12 - 1]          # noqa: E731
    return V(QA, QM) - V(QB, QM) - V(QA, QN) + V(QB, QN)


def r_exact(a, sigma, layer=None, npts=20, edges=EDGES):
    """R = (1/(pi a)) * integral of the quadrupole potential over x = k a, composite Gauss-Legendre."""
    xg, wg = leggauss(npts)
    tot = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
        tot = tot + sum(w * 0.5 * (hi - lo) * integrand(x, sigma, layer) for x, w in zip(xs, wg))
    return tot / (np.pi * a)


def disc_mesh(a, nb):
    th = np.radians(90) + 2 * np.pi * np.arange(nb) / nb
    bpts = np.c_[a * np.cos(th), a * np.sin(th)]
    h = 2 * np.pi * a / nb
    xs = np.arange(-a, a + h, h); ys = np.arange(-a, a + h, h * np.sqrt(3) / 2)
    gx, gy = np.meshgrid(xs, ys); gx = gx + (np.arange(len(ys))[:, None] % 2) * h / 2
    g = np.c_[gx.ravel(), gy.ravel()]
    g = g[np.hypot(g[:, 0], g[:, 1]) < a - 0.6 * h]
    v = np.vstack([bpts, g]); t = Delaunay(v).simplices
    p = v[t]; ar = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    t = t[ar > 1e-12 * h * h]
    en = np.array([j * nb // 12 for j in range(12)])
    return v, t, en


def gl_logk(radius, n=64, kmin_r=1e-4, kmax_r=2000.0):
    """Near-exact k-integration: Gauss-Legendre in ln k over a wide range."""
    x, wq = leggauss(n); lo, hi = np.log(kmin_r / radius), np.log(kmax_r / radius)
    k = np.exp(0.5 * (hi - lo) * x + 0.5 * (hi + lo)); w = 0.5 * (hi - lo) * wq * k
    return k, w / np.pi


def _err(R, ref):
    e = R / ref - 1
    return dict(median_abs_err_pct=np.median(np.abs(e)) * 100, median_signed_err_pct=np.median(e) * 100,
                max_abs_err_pct=np.max(np.abs(e)) * 100, sd_log10=np.std(np.log10(R / ref)))


def solver():
    # the solver indexes electrodes as log.M - 1; with 0-based QA..QN this is a uniform cyclic relabelling,
    # which leaves every disc result unchanged (the reference depends only on electrode separations)
    log = SimpleNamespace(A=QA, B=QB, M=QM, N=QN)
    a, sig = A_DISC, SIG
    ref = r_exact(a, sig)
    rows = []
    for nb in (48, 96, 192, 384):
        v, t, en = disc_mesh(a, nb); sc = np.full(len(t), sig)
        for nk in (16, 32, 64, 256):
            rows.append(dict(case="uniform disc", boundary_nodes=nb, nodes=len(v), nk=nk,
                             **_err(fem2d.forward_R_25d(v, t, sc, log, en, a, nk=nk), ref)))
    # resistive core: radius a/2, 5x more resistive
    layer = lambda x: g_layer_correction(x, a, 0.5 * a, sig / 5, sig)   # noqa: E731
    ref_l = r_exact(a, sig, layer)
    for nb in (48, 96, 192):
        v, t, en = disc_mesh(a, nb); cen = v[t].mean(1)
        sc = np.where(np.hypot(cen[:, 0], cen[:, 1]) < 0.5 * a, sig / 5, sig)
        for nk in (32, 256):
            rows.append(dict(case="resistive core", boundary_nodes=nb, nodes=len(v), nk=nk,
                             **_err(fem2d.forward_R_25d(v, t, sc, log, en, a, nk=nk), ref_l)))
    pd.DataFrame(rows).to_csv(OUT / "solver_convergence.csv", index=False)
    # split into wavenumber-rule error and mesh error
    rows = []
    for nk in (16, 32, 64, 256):
        k, w = fem2d.wavenumbers(a, nk)
        q = sum(wi * integrand(ki * a, sig) for ki, wi in zip(k, w))
        rows.append(dict(source="wavenumbers only", setting=f"nk={nk}", **_err(q, ref)))
    orig = fem2d.wavenumbers
    for nb in (48, 96, 192, 384):
        v, t, en = disc_mesh(a, nb); sc = np.full(len(t), sig)
        fem2d.wavenumbers = lambda radius, n=32, kmin_r=0.02, kmax_r=200.0: gl_logk(radius)   # noqa: E731
        try:
            R = fem2d.forward_R_25d(v, t, sc, log, en, a, nk=64)
        finally:
            fem2d.wavenumbers = orig
        rows.append(dict(source="mesh only", setting=f"{nb} boundary nodes", **_err(R, ref)))
    pd.DataFrame(rows).to_csv(OUT / "solver_error_decomposition.csv", index=False)
    # stem length: share of each reading carried by wavelengths longer than L
    xs = np.concatenate([np.geomspace(1e-5, 1, 400), np.linspace(1, 200, 4000)[1:]])
    vals = np.array([integrand(x, sig) for x in xs]); tot = np.trapezoid(vals, xs, axis=0)
    rows = []
    for L in (0.5, 1.0, 2.0):
        m = xs <= a / L
        share = np.abs(np.trapezoid(vals[m], xs[m], axis=0) / tot)
        rows.append(dict(stem_length_m=L, median_share_pct=np.median(share) * 100, max_share_pct=share.max() * 100))
    pd.DataFrame(rows).to_csv(OUT / "stem_length_share.csv", index=False)
    print("solver checks written")


def calibration():
    q = pd.read_csv(HERE / "quadrupoles_long.csv"); ps = pd.read_csv(HERE / "per_survey.csv")
    clean = set(ps.loc[ps.B_log_r >= 0.76, "survey"])
    rows = []
    for subset, keep in (("all", None), ("clean", clean)):
        for m in ("R_B", "R_clip", "R_C", "R_D"):
            d = q[["survey", "R_meas", m]].dropna()
            if keep is not None:
                d = d[d.survey.isin(keep)]
            d = d.assign(lr=np.log10(np.abs(d.R_meas) / np.abs(d[m])))
            bias = d.groupby("survey").lr.median(); b = bias.to_numpy()
            loso = {s: np.median(np.delete(b, i)) for i, s in enumerate(bias.index)}   # leave-one-scan-out factor
            d["lr_loso"] = d.lr - d.survey.map(loso); d["lr_own"] = d.lr - d.survey.map(bias)
            g = d.groupby("survey")
            rows.append(dict(subset=subset, model=m, n_scans=len(bias), n_quad=len(d),
                             global_ratio=10 ** np.median(b), ratio_p5=10 ** np.percentile(b, 5), ratio_p95=10 ** np.percentile(b, 95),
                             rms_uncal=g.lr.apply(lambda x: np.sqrt(np.mean(x ** 2))).median(),
                             rms_loso=g.lr_loso.apply(lambda x: np.sqrt(np.mean(x ** 2))).median(),
                             misfit_own=g.lr_own.std(ddof=0).median(),
                             within_x2_uncal=np.mean(np.abs(d.lr) < np.log10(2))))
    pd.DataFrame(rows).to_csv(OUT / "calibration_summary.csv", index=False)
    print("calibration written")


def image_mesh(rdir, shift_cm=None, rim_cm=0.0, n_boundary=48):
    """As run_voltages.image_mesh, with optional electrode shifts along the outline and an outward rim offset."""
    o = pd.read_csv(rdir / "outline_cm.csv")[["x_cm", "y_cm"]].to_numpy()
    if np.allclose(o[0], o[-1]):
        o = o[:-1]
    e = pd.read_csv(rdir / "electrodes.csv").sort_values("electrode")[["x_cm", "y_cm"]].to_numpy()
    if len(e) != 12:
        return None
    if rim_cm:
        c = o.mean(0)
        for arr in (o, e):
            v = arr - c; r = np.hypot(v[:, 0], v[:, 1])[:, None]; arr[:] = c + v * (1 + rim_cm / r)
    oc = np.vstack([o, o[:1]]); seg = np.linalg.norm(np.diff(oc, axis=0), axis=1)
    sacc = np.r_[0, np.cumsum(seg)]; per = sacc[-1]
    at = lambda sv: np.c_[np.interp(sv % per, sacc, oc[:, 0]), np.interp(sv % per, sacc, oc[:, 1])]   # noqa: E731
    sb = np.linspace(0, per, n_boundary, endpoint=False)
    s_e = sacc[np.argmin(((o[:, None, :] - e[None]) ** 2).sum(-1), 0)].astype(float)
    if shift_cm is not None:
        s_e = (s_e + shift_cm) % per
    e_idx = []
    for se in s_e:
        dist = np.abs((sb - se + per / 2) % per - per / 2); dist[e_idx] = np.inf
        j = int(np.argmin(dist)); sb[j] = se; e_idx.append(j)
    bpts = at(sb); h = per / n_boundary
    xs = np.arange(o[:, 0].min(), o[:, 0].max() + h, h); ys = np.arange(o[:, 1].min(), o[:, 1].max() + h, h * np.sqrt(3) / 2)
    gx, gy = np.meshgrid(xs, ys); gx = gx + (np.arange(len(ys))[:, None] % 2) * h / 2
    g = np.c_[gx.ravel(), gy.ravel()]; path = MPath(bpts); g = g[path.contains_points(g)]
    g = g[np.min(((g[:, None, :] - bpts[None]) ** 2).sum(-1), 1) > (0.6 * h) ** 2]
    pts = np.vstack([bpts, g]); tri = Delaunay(pts).simplices; p = pts[tri]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    keep = path.contains_points(p.mean(1)) & (area > 1e-6 * h * h); tri = tri[keep]
    used = np.unique(tri); remap = -np.ones(len(pts), int); remap[used] = np.arange(len(used))
    return pts[used] / 100.0, remap[tri], remap[np.array(e_idx)], float(np.sqrt(area[keep].sum() / 1e4 / np.pi))


def forward_image(rdir, log, **kw):
    im = image_mesh(rdir, **kw)
    if im is None:
        return None
    iv, it, ien, irad = im
    rho, _ = rv.sample_raster(rdir, iv[it].mean(1) * 100)
    return fem2d.forward_R_25d(iv, it, 1.0 / rho, log, ien, irad, nk=rv.NK)


def robustness():
    rng = np.random.default_rng(20261216)
    dec = rv.decoded_dirs()
    surveys = [s for s in rv.ert_data.build_index(str(rv.HAG)) if s.usable and Path(s.path).stem in dec]
    rows = []
    for s in surveys:
        sid = Path(s.path).stem; mesh, log = s.load_model(), s.load_log()
        verts, tris = mesh.vertices
        en = fem2d.electrode_nodes(verts, tris, mesh.centre, 12, rv.START_DEG, rv.CLOCKWISE)
        rt = mesh.rho; srt = np.sort(rt); k = rv.trim_count(len(srt)); lo, hi = srt[k], srt[len(srt) - 1 - k]
        ri, _ = rv.decoded_rho(dec[sid], mesh)
        rE = np.where((rt < lo) | (rt > hi), rt, ri)          # Test E: decoded inside the scale, model file in clipped cells
        Rm = log.R
        row = dict(survey=sid, cohort=s.cohort)
        for kk, vv in rv.metrics(Rm, fem2d.forward_R_25d(verts, tris, 1.0 / rE, log, en, mesh.radius, nk=rv.NK)).items():
            row[f"E_{kk}"] = vv
        RD0 = forward_image(dec[sid], log)
        if RD0 is not None:
            for kk, vv in rv.metrics(Rm, RD0).items():
                row[f"D0_{kk}"] = vv
            for d in (0.1, 0.2, 0.3):                         # electrode shifts of 1, 2, 3 mm, 3 random draws each
                mis, dev = [], []
                for _ in range(3):
                    Rp = forward_image(dec[sid], log, shift_cm=rng.choice([-1.0, 1.0], 12) * d)
                    mis.append(rv.metrics(Rm, Rp)["resid_sd"]); dev.append(rv.metrics(RD0, Rp)["resid_sd"])
                row[f"Dsh{int(d * 10)}mm_resid_sd"] = np.mean(mis); row[f"Dsh{int(d * 10)}mm_vs_D0_sd"] = np.mean(dev)
            for kk, vv in rv.metrics(Rm, forward_image(dec[sid], log, rim_cm=0.3)).items():
                row[f"Drim_{kk}"] = vv
        # decoded electrodes against the instrument mesh's electrode nodes (mm)
        e = pd.read_csv(dec[sid] / "electrodes.csv").sort_values("electrode")[["x_cm", "y_cm"]].to_numpy()
        if len(e) == 12:
            pm = verts[en] * 100.0; c = np.asarray(mesh.centre) * 100.0
            row["electrode_offset_median_mm"] = np.median(np.hypot(*(e - pm).T)) * 10
            row["electrode_offset_radial_median_mm"] = np.median(np.hypot(*(e - c).T) - np.hypot(*(pm - c).T)) * 10
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "robustness_per_scan.csv", index=False)
    print("robustness written")


def stats():
    ps = pd.read_csv(HERE / "per_survey.csv"); rb = pd.read_csv(OUT / "robustness_per_scan.csv")
    m = ps.merge(rb.drop(columns=["cohort"]), on="survey"); m["tree_id"] = m.cohort + "|" + m.tree.astype(str)
    tests = [("D-B log r", "D_log_r", "B_log_r"), ("D-B misfit", "D_resid_sd", "B_resid_sd"),
             ("clip-B misfit", "clip_resid_sd", "B_resid_sd"), ("C-clip misfit", "C_resid_sd", "clip_resid_sd"),
             ("C-E misfit", "C_resid_sd", "E_resid_sd"), ("E-B misfit", "E_resid_sd", "B_resid_sd"),
             ("D-C log r", "D_log_r", "C_log_r"), ("Drim-D log r", "Drim_log_r", "D0_log_r")]
    rows = []
    for subset, d in (("clean", m[m.B_log_r >= 0.76]), ("all", m)):
        rng = np.random.default_rng(7)
        trees = d.tree_id.unique(); idx = {t: d.index[d.tree_id == t] for t in trees}
        for name, a, b in tests:
            x = d[a] - d[b]; xt = x.groupby(d.tree_id).mean()
            # cluster bootstrap: trees drawn with replacement, each drawn tree contributes all its scans,
            # repeated draws enter with their multiplicity; statistic = median per-scan difference
            boots = [np.median(x.loc[np.concatenate([idx[t] for t in rng.choice(trees, len(trees))])]) for _ in range(2000)]
            rows.append(dict(subset=subset, test=name, n_scans=len(d), n_trees=len(trees), median_scan_diff=x.median(),
                             p_scan=wilcoxon(d[a], d[b]).pvalue, median_tree_mean_diff=xt.median(), p_tree=wilcoxon(xt).pvalue,
                             ci95_lo=np.percentile(boots, 2.5), ci95_hi=np.percentile(boots, 97.5)))
    pd.DataFrame(rows).to_csv(OUT / "tree_clustered_tests.csv", index=False)
    nz = ps.assign(tree_id=ps.cohort + "|" + ps.tree.astype(str)); nz = nz[nz.cohort.isin(["16yr", "young", "rose"])]
    tn = nz.groupby("tree_id").agg(noise=("meas_reciprocal_noise", "median"), rose=("cohort", lambda s: (s == "rose").all()))
    u = mannwhitneyu(tn[~tn.rose].noise, tn[tn.rose].noise)
    cl = m[m.B_log_r >= 0.76]
    rho = spearmanr(cl.electrode_offset_median_mm, cl.B_log_r - cl.D0_log_r)
    pd.DataFrame([dict(noise_tree_level_p=u.pvalue, electrode_offset_vs_image_loss_rho=rho[0], electrode_offset_vs_image_loss_p=rho[1])]
                 ).to_csv(OUT / "other_tests.csv", index=False)
    print("stats written")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    steps = {"solver": solver, "calibration": calibration, "robustness": robustness, "stats": stats}
    for name in (steps if MODE == "all" else [MODE]):
        steps[name]()
