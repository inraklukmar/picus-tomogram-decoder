"""Paper 1: analyses added in revision.

  1. Centroid sampling against the mean of all image pixels inside each triangle; errors by pixel footprint and
     for boundary against interior cells.
  2. Clipping-count consistency: where each read scale end falls in the sorted true resistivities, and which
     clipping factors fit every scan.
  3. Scan-level statistics with tree-cluster bootstrap intervals (2000 resamples, seed 11), by electrode count
     and colour-step size.
  4. Warning performance (sensitivity, specificity) for versions 1 and 1.3 on the held-out scans.
  5. Error against colour-step size: fit through the origin (bootstrap interval, R^2) and with free intercept.
  6. Sensitivity: rescoring mismatched scans with the displayed clipping counts; bootstrap with unidentified scans
     pooled per set; pooled Bland-Altman limits on unique held-out scans from per-scan moments.

Code only. Reads the decoded outputs (results/, results_holdout/), the per-scan accuracy tables written by
evaluate_truth.py (validation/, validation_holdout/, validation_holdout_v1/) and the model files in place;
writes tables to validation/review_checks/ (kept out of the repository by .gitignore).

Usage, from the repository root:
  python validation/review_checks_p1.py young=<dir> cores=<dir> logs=<dir> \
      sandal16=<dir> iwst=<dir> rosewood=<dir> pongamia=<dir> [trees=<csv with columns scan,tree>]
The first three labels are the development sets, the rest the held-out sets (as for evaluate_truth.py).
"""
import ast
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from validation.evaluate_truth import find_truth, scan_id, trim_count, TEMPLATE_IMAGES   # noqa: E402

OUT = HERE / "validation" / "review_checks"
DEV = ("young", "cores", "logs")


def mae(e):
    return (10 ** np.mean(np.abs(e)) - 1) * 100


def per_cell(d, truth_file, split, label):
    t = np.loadtxt(truth_file); rt = t[:, 6]; n = len(rt)
    P = t[:, :6].reshape(n, 3, 2) * 100
    r = np.load(d / "raster.npz"); X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
    cen = P.mean(1)
    rec_c = rho[np.argmin(np.abs(Y[:, None] - cen[None, :, 1]), 0), np.argmin(np.abs(X[:, None] - cen[None, :, 0]), 0)]
    lr = np.where((rho > 0) & np.isfinite(rho), np.log10(np.where(rho > 0, rho, 1)), np.nan)
    rec_a = np.full(n, np.nan); npx = np.zeros(n, int)
    for k in range(n):
        (x1, y1), (x2, y2), (x3, y3) = P[k]
        ix = np.where((X >= min(x1, x2, x3)) & (X <= max(x1, x2, x3)))[0]
        iy = np.where((Y >= min(y1, y2, y3)) & (Y <= max(y1, y2, y3)))[0]
        if len(ix) == 0 or len(iy) == 0:
            continue
        gx, gy = np.meshgrid(X[ix], Y[iy])
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        l1 = ((y2 - y3) * (gx - x3) + (x3 - x2) * (gy - y3)) / det
        l2 = ((y3 - y1) * (gx - x3) + (x1 - x3) * (gy - y3)) / det
        vals = lr[np.ix_(iy, ix)][(l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)]
        vals = vals[np.isfinite(vals)]
        npx[k] = len(vals)
        if len(vals):
            rec_a[k] = 10 ** vals.mean()
    s = np.sort(rt); te = trim_count(n)
    inside = (rt >= s[te]) & (rt <= s[n - 1 - te])
    keys = [tuple(p) for p in np.round(P.reshape(-1, 2), 5)]
    uid = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    vid = np.array([uid[k] for k in keys]).reshape(n, 3)
    edges = lambda tr: (tuple(sorted((tr[0], tr[1]))), tuple(sorted((tr[1], tr[2]))), tuple(sorted((tr[0], tr[2]))))  # noqa: E731
    ec = Counter(e for tr in vid for e in edges(tr))
    boundary = np.array([any(ec[e] == 1 for e in edges(tr)) for tr in vid])
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    cells = pd.DataFrame(dict(split=split, set=label, scan=scan_id(d.name), inside=inside, boundary=boundary, area_cm2=area,
                              n_pixels=npx, e_centroid=np.log10(rec_c) - np.log10(rt), e_area=np.log10(rec_a) - np.log10(rt)))
    meta = json.loads((d / "meta.json").read_text())
    pos = lambda v: (lambda m: (int(m.min()), int(m.max())) if len(m) else (-1, -1))(np.where(np.abs(s - v) <= 1.0)[0])  # noqa: E731
    ends = dict(split=split, set=label, scan=scan_id(d.name), n_cells=n, t_rule=te,
                lo_read=meta["scale_lo"], hi_read=meta["scale_hi"], lo_pos=pos(meta["scale_lo"]), hi_pos=pos(meta["scale_hi"]))
    return cells, ends


def fits(df, fac):
    t = np.round(fac * df.n_cells).astype(int)
    return sum(p[0] <= k <= p[1] and q[0] <= n - 1 - k <= q[1] for p, q, n, k in zip(df.lo_pos, df.hi_pos, df.n_cells, t))


def main(args):
    kv = dict(a.split("=", 1) for a in args if "=" in a)
    trees_csv = kv.pop("trees", None)
    roots = list(kv.items())
    OUT.mkdir(parents=True, exist_ok=True)
    cell_tabs, ends, seen = [], [], set()
    for split, labels in (("results", DEV), ("results_holdout", tuple(k for k, _ in roots if k not in DEV))):
        rr = [(k, v) for k, v in roots if k in labels]
        for d in sorted(p for p in (HERE / split).iterdir() if (p / "raster.npz").exists()):
            sid = scan_id(d.name)
            if sid in TEMPLATE_IMAGES or sid in seen:
                continue
            label, tf = find_truth(sid, rr)
            if tf is None:
                continue
            seen.add(sid)
            c, e = per_cell(d, tf, split, label); cell_tabs.append(c); ends.append(e)
    cells = pd.concat(cell_tabs, ignore_index=True); ends = pd.DataFrame(ends)

    # 1. sampling
    ci = cells[cells.inside & np.isfinite(cells.e_centroid) & np.isfinite(cells.e_area)].copy()
    per = ci.groupby(["split", "scan"]).apply(lambda g: pd.Series(dict(
        mae_centroid=mae(g.e_centroid), mae_pixel_mean=mae(g.e_area),
        mae_area_weighted=(10 ** np.average(np.abs(g.e_centroid), weights=g.area_cm2) - 1) * 100)), include_groups=False)
    per.groupby("split").median().to_csv(OUT / "sampling_per_scan_medians.csv")
    # share of the stem cross-section (by area) covered by the scored cells
    area = cells.groupby(["split", "scan"]).apply(lambda g: 100 * g.area_cm2[g.inside].sum() / g.area_cm2.sum(), include_groups=False)
    area.groupby(level=0).describe().to_csv(OUT / "scored_area_share.csv")
    ci["footprint"] = pd.cut(ci.n_pixels, [0, 10, 25, 50, 100, 1e9], labels=["1-10", "11-25", "26-50", "51-100", ">100"])
    ci.groupby(["split", "footprint"], observed=True).apply(lambda g: pd.Series(dict(cells=len(g), mae_centroid=mae(g.e_centroid),
        mae_pixel_mean=mae(g.e_area))), include_groups=False).to_csv(OUT / "sampling_by_footprint.csv")
    ci.groupby(["split", "boundary"]).apply(lambda g: pd.Series(dict(cells=len(g), mae_centroid=mae(g.e_centroid),
        mae_pixel_mean=mae(g.e_area))), include_groups=False).to_csv(OUT / "sampling_boundary_vs_interior.csv")

    # 2. clipping counts
    ends["fits_rule"] = [p[0] <= t <= p[1] and q[0] <= n - 1 - t <= q[1] for p, q, n, t in zip(ends.lo_pos, ends.hi_pos, ends.n_cells, ends.t_rule)]
    ends.to_csv(OUT / "scale_end_positions.csv", index=False)
    grid = np.arange(0.0500, 0.0540, 0.00005)
    pd.DataFrame(dict(factor=grid, dev=[fits(ends[ends.split == "results"], f) for f in grid],
                      held_out=[fits(ends[ends.split == "results_holdout"], f) for f in grid])).to_csv(OUT / "clipping_factor_scan.csv", index=False)
    # rescore the mismatched scans with the clipping counts implied by the displayed scale ends
    rows = []
    for _, e in ends[~ends.fits_rule].iterrows():
        label, tf = find_truth(e.scan, roots)
        d = next(p for p in (HERE / e.split).iterdir() if scan_id(p.name) == e.scan)
        t = np.loadtxt(tf); rt = t[:, 6]; n = len(rt); cen = t[:, :6].reshape(n, 3, 2).mean(1) * 100
        r = np.load(d / "raster.npz"); X, Y, rho = r["x_cm"], r["y_cm"], r["rho"]
        rec = rho[np.argmin(np.abs(Y[:, None] - cen[None, :, 1]), 0), np.argmin(np.abs(X[:, None] - cen[None, :, 0]), 0)]
        s = np.sort(rt)
        def score(tl, th):
            ins = (rt >= s[tl]) & (rt <= s[n - 1 - th]) & np.isfinite(rec)
            return mae(np.log10(rec[ins]) - np.log10(rt[ins]))
        tl = int(round(np.mean(e.lo_pos))) if e.lo_pos[0] >= 0 else e.t_rule
        th = n - 1 - int(round(np.mean(e.hi_pos))) if e.hi_pos[0] >= 0 else e.t_rule
        rows.append(dict(scan_cells=n, t_rule=e.t_rule, t_lo_displayed=tl, t_hi_displayed=th,
                         excluded_rule_pct=200 * e.t_rule / n, excluded_displayed_pct=100 * (tl + th) / n,
                         mae_rule=score(e.t_rule, e.t_rule), mae_displayed=score(tl, th)))
    pd.DataFrame(rows).to_csv(OUT / "clipping_count_sensitivity.csv", index=False)

    # 3. scan-level statistics with tree-cluster bootstrap
    tree_of = {}
    if trees_csv:
        tt = pd.read_csv(trees_csv); tree_of = dict(zip(tt.scan, tt.tree))
    rng = np.random.default_rng(11)
    rows = []
    for name, folder in (("development", "validation"), ("held-out v1", "validation_holdout_v1"), ("held-out v1.3", "validation_holdout")):
        df = pd.read_csv(HERE / folder / "accuracy_per_scan.csv")
        df = df[~df.template_image].drop_duplicates("scan").reset_index(drop=True)
        df["cluster"] = [tree_of.get(s, "scan|" + s) for s in df.scan]
        cl = df.cluster.unique(); idx = {c: df.index[df.cluster == c] for c in cl}
        for col in ("mae_pct", "r_log", "bias_pct"):
            b = [np.median(df.loc[np.concatenate([idx[c] for c in rng.choice(cl, len(cl))]), col]) for _ in range(2000)]
            rows.append(dict(set=name, metric=col, scans=len(df), clusters=len(cl), median=df[col].median(),
                             ci95_lo=np.percentile(b, 2.5), ci95_hi=np.percentile(b, 97.5), p95=df[col].quantile(0.95)))
        df["step_band"] = pd.cut(df.colour_step_pct, [0, 0.5, 0.8, 1.2, 10], labels=["<0.5%", "0.5-0.8%", "0.8-1.2%", ">1.2%"])
        df.groupby("electrodes_found").mae_pct.describe(percentiles=[0.5, 0.95]).to_csv(OUT / f"by_electrodes_{folder}.csv")
        df.groupby("step_band", observed=True).mae_pct.describe(percentiles=[0.5, 0.95]).to_csv(OUT / f"by_colour_step_{folder}.csv")
        if folder != "validation":
            # 4. warnings against scans above 10 % error
            w = df["flags"].fillna("").astype(str).str.strip() != ""; big = df.mae_pct > 10
            pd.DataFrame([dict(tp=(w & big).sum(), fn=(~w & big).sum(), fp=(w & ~big).sum(), tn=(~w & ~big).sum())]
                         ).to_csv(OUT / f"warnings_{folder}.csv", index=False)
            if folder == "validation_holdout":
                # 5. error against colour step, unwarned scans
                u = df[~w]; x, y = u.colour_step_pct.to_numpy(), u.mae_pct.to_numpy()
                slope = (x * y).sum() / (x * x).sum()
                boots = []
                for _ in range(2000):
                    i = rng.integers(0, len(x), len(x)); boots.append((x[i] * y[i]).sum() / (x[i] ** 2).sum())
                A = np.c_[np.ones_like(x), x]; coef = np.linalg.lstsq(A, y, rcond=None)[0]
                pd.DataFrame([dict(n=len(x), slope_origin=slope, slope_ci95_lo=np.percentile(boots, 2.5), slope_ci95_hi=np.percentile(boots, 97.5),
                                   r2_origin=1 - ((y - slope * x) ** 2).sum() / ((y - y.mean()) ** 2).sum(),          # centred
                                   r2_origin_uncentred=1 - ((y - slope * x) ** 2).sum() / (y ** 2).sum(),
                                   intercept_free=coef[0], slope_free=coef[1], r2_free=1 - ((y - A @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                                   pearson=pearsonr(x, y)[0], spearman=spearmanr(x, y)[0])]).to_csv(OUT / "colour_step_fit.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "scan_level_stats.csv", index=False)
    # sensitivity: unidentified scans pooled into one cluster per set (most conservative grouping)
    rows = []
    for name, folder in (("development", "validation"), ("held-out v1", "validation_holdout_v1")):
        df = pd.read_csv(HERE / folder / "accuracy_per_scan.csv")
        df = df[~df.template_image].drop_duplicates("scan").reset_index(drop=True)
        df["cluster"] = [tree_of.get(s, "set|" + ds) for s, ds in zip(df.scan, df.dataset)]
        r2 = np.random.default_rng(11); cl = df.cluster.unique(); idx = {c: df.index[df.cluster == c] for c in cl}
        b = [np.median(df.loc[np.concatenate([idx[c] for c in r2.choice(cl, len(cl))]), "mae_pct"]) for _ in range(2000)]
        rows.append(dict(set=name, clusters=len(cl), ci95_lo=np.percentile(b, 2.5), ci95_hi=np.percentile(b, 97.5)))
    pd.DataFrame(rows).to_csv(OUT / "bootstrap_grouping_sensitivity.csv", index=False)
    # pooled Bland-Altman limits on the 163 unique held-out scans, exactly from per-scan moments
    # (version 1 kept only per-scan results: cells, mean log error via bias_pct, RMS log error via rmse_pct)
    rows = []
    for name, folder in (("held-out v1", "validation_holdout_v1"), ("held-out v1.3", "validation_holdout")):
        df = pd.read_csv(HERE / folder / "accuracy_per_scan.csv"); df = df[~df.template_image]
        for subset, d in (("all images", df), ("unique scans", df.drop_duplicates("scan"))):
            n = d.cells_compared.to_numpy(float); m = np.log10(1 + d.bias_pct.to_numpy() / 100); q = np.log10(1 + d.rmse_pct.to_numpy() / 100)
            N = n.sum(); mu = (n * m).sum() / N; sd = np.sqrt(((n * q ** 2).sum() / N - mu ** 2) * N / (N - 1))
            rows.append(dict(set=name, subset=subset, scans=len(d), cells=int(N), bias_pct=(10 ** mu - 1) * 100,
                             loa_lo_pct=(10 ** (mu - 1.96 * sd) - 1) * 100, loa_hi_pct=(10 ** (mu + 1.96 * sd) - 1) * 100))
    pd.DataFrame(rows).to_csv(OUT / "bland_altman_from_scan_moments.csv", index=False)
    print("written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
