"""
ert_data.py — loader for PICUS TreeTronic ERT survey triplets.

Each survey = <stamp>.model  (x1 y1 x2 y2 x3 y3 rho ; one FEM triangle per row, metres, ohm·m)
              <stamp>.xlsx   (SL.NO, A, B, M, N, I, V, PWM ; one quadrupole per row)
              <stamp>*_ERT.jpg (rendered tomogram)

Public API
----------
build_index(root)            -> list[Survey]   (deduped, tree-grouped, flagged)
Survey.load_model()          -> Mesh   (tri xyz, rho, area, centroid, radius, centre)
Survey.load_log()            -> Log    (A,B,M,N,I,V,PWM as int/float arrays; R = V/I)
rasterize(mesh, n=64)        -> (grid[n,n] of rho, mask[n,n] inside-trunk)   unit-disc coords
electrode_positions(mesh, n_elec) -> (n_elec, 2) ring positions on the trunk boundary
"""
from __future__ import annotations
import os, re, glob, hashlib, json
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np
import openpyxl

STAMP_RE = re.compile(r"(\d{8})_(\d{6})_LT_(\d{8})_(\d{6})")

# folders that hold duplicates or are excluded
EXCLUDE_DIR_PARTS = ("KT Nelmanagal", "MODEL FILES", "hagalwadi photos")
COHORT_OF = {
    "16 YEARS SANDAL WOOD": ("sandalwood", "16yr"),
    "YOUNG SANDAL WOOD":    ("sandalwood", "young"),
    "TREE IWST CAMPUS":     ("not recorded", "iwst"),   # test trees, species not recorded
    "ROSE WOOD":            ("rosewood", "rose"),
    "Red sanders":          ("redsanders", "red"),
    "PONGAMIA":             ("pongamia", "pong"),
}


@dataclass
class Mesh:
    tri: np.ndarray        # (T,3,2) vertex coords [m]
    rho: np.ndarray        # (T,) ohm·m
    @property
    def area(self):
        x, y = self.tri[:, :, 0], self.tri[:, :, 1]
        return 0.5 * np.abs(x[:, 0]*(y[:, 1]-y[:, 2]) + x[:, 1]*(y[:, 2]-y[:, 0]) + x[:, 2]*(y[:, 0]-y[:, 1]))
    @property
    def centroid(self):
        return self.tri.mean(axis=1)
    @property
    def centre(self):
        a = self.area
        return (self.centroid * a[:, None]).sum(0) / a.sum()
    @property
    def radius(self):            # equivalent radius from total area
        return float(np.sqrt(self.area.sum() / np.pi))
    @property
    def vertices(self):
        """unique vertex table + (T,3) index array."""
        pts = self.tri.reshape(-1, 2)
        uniq, inv = np.unique(np.round(pts, 7), axis=0, return_inverse=True)
        return uniq, inv.reshape(-1, 3)


@dataclass
class Log:
    A: np.ndarray; B: np.ndarray; M: np.ndarray; N: np.ndarray
    I: np.ndarray; V: np.ndarray; PWM: np.ndarray
    @property
    def R(self):
        return self.V / self.I
    @property
    def n_elec(self):
        return int(max(self.A.max(), self.B.max(), self.M.max(), self.N.max()))
    def __len__(self):
        return len(self.A)


@dataclass
class Survey:
    path: str                    # path to .model (relative to root)
    species: str
    cohort: str
    tree: str                    # e.g. "16yr/T7"  (folder-derived tree id)
    stamp: str
    order_in_tree: int = -1      # chronological index within tree folder (0,1,2 ...)
    n_tri: int = 0
    diam_cm: float = 0.0
    rho_min: float = 0.0; rho_med: float = 0.0; rho_max: float = 0.0
    n_quad: int = 0
    n_elec: int = 0
    has_jpg: bool = False
    log_ok: bool = True
    model_md5: str = ""
    duplicate_of: Optional[str] = None
    flags: list = field(default_factory=list)
    _root: str = ""

    # --- loaders -------------------------------------------------------
    def load_model(self) -> Mesh:
        a = np.loadtxt(os.path.join(self._root, self.path))
        return Mesh(a[:, :6].reshape(-1, 3, 2), a[:, 6])

    def load_log(self) -> Log:
        xl = os.path.join(self._root, self.path[:-6] + ".xlsx")
        ws = openpyxl.load_workbook(xl, data_only=True, read_only=True).active
        rows = [r for r in ws.iter_rows(min_row=2, values_only=True)
                if r and isinstance(r[1], (int, float))]
        arr = np.array([r[1:8] for r in rows], dtype=float)
        return Log(*(arr[:, i].astype(int) for i in range(4)), arr[:, 4], arr[:, 5], arr[:, 6])

    def jpg_path(self):
        g = glob.glob(os.path.join(self._root, self.path[:-6] + "*.jpg"))
        return g[0] if g else None

    @property
    def usable(self):
        return self.duplicate_of is None and self.log_ok and self.n_elec == 12 and self.n_quad in (107, 108) \
            and not any(f.startswith("EXCLUDE") for f in self.flags)


# --------------------------------------------------------------------------
def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:10]


def build_index(root: str, cache: Optional[str] = None) -> list[Survey]:
    root = os.path.abspath(root)
    if cache and os.path.exists(cache):
        recs = json.load(open(cache))
        out = []
        for r in recs:
            s = Survey(**r); s._root = root; out.append(s)
        return out

    surveys: list[Survey] = []
    for m in sorted(glob.glob(os.path.join(root, "**", "*.model"), recursive=True)):
        rel = os.path.relpath(m, root)
        parts = rel.split(os.sep)
        if any(x in parts for x in EXCLUDE_DIR_PARTS):
            continue
        top = parts[0]
        species, cohort = COHORT_OF.get(top, ("unknown", top))
        # tree id: sub-folder if present, else the stamp itself (IWST flat folder = one survey per tree unless same mesh)
        sub = parts[1] if len(parts) > 2 else ""
        tree = f"{cohort}/{sub}" if re.fullmatch(r"T\d+[A-Z]?", sub) else f"{cohort}/{os.path.basename(m)[:-6][-6:]}"
        mo = STAMP_RE.search(os.path.basename(m))
        stamp = mo.group(3) + "_" + mo.group(4) if mo else os.path.basename(m)[:-6]
        s = Survey(path=rel, species=species, cohort=cohort, tree=tree, stamp=stamp, _root=root)
        try:
            mesh = s.load_model()
            s.n_tri = len(mesh.rho); s.diam_cm = round(200 * mesh.radius, 1)
            s.rho_min, s.rho_med, s.rho_max = (round(float(f(mesh.rho)), 1) for f in (np.min, np.median, np.max))
            s.model_md5 = _md5(m)
        except Exception as e:
            s.flags.append(f"EXCLUDE model_unreadable:{e}")
        try:
            log = s.load_log()
            s.n_quad, s.n_elec = len(log), log.n_elec
            if len(log) == 0: raise ValueError("empty log")
            if np.isnan(log.V).any() or (log.I <= 0).any(): s.flags.append("log_bad_values")
        except Exception as e:
            s.log_ok = False; s.flags.append(f"EXCLUDE log_unreadable:{e}")
        s.has_jpg = s.jpg_path() is not None
        surveys.append(s)

    # dedupe on model content: keep first occurrence (sorted path order)
    seen = {}
    for s in surveys:
        if s.model_md5 in seen:
            s.duplicate_of = seen[s.model_md5].path
        elif s.model_md5:
            seen[s.model_md5] = s

    # NOTE: PICUS generates the mesh purely from the entered diameter + electrode count, so an
    # identical vertex set means "same entered diameter", NOT "same tree" (Pongamia and three
    # Red-sanders surveys share one mesh). Flag only; never merge trees on this basis.
    geo = {}
    for s in surveys:
        if s.duplicate_of is None and s.model_md5 and not re.search(r"/T\d+[A-Z]?$", s.tree):
            try:
                v = s.load_model().vertices[0]
                key = hashlib.md5(np.round(v, 5).tobytes()).hexdigest()[:10]
                if key in geo: s.flags.append(f"same_mesh_as:{geo[key]}")
                else: geo[key] = s.tree
            except Exception: pass

    # chronological order within each tree folder
    by_tree = {}
    for s in surveys:
        if s.duplicate_of is None: by_tree.setdefault(s.tree, []).append(s)
    for tree, ss in by_tree.items():
        for i, s in enumerate(sorted(ss, key=lambda s: s.stamp)):
            s.order_in_tree = i

    # heuristic flags
    for s in surveys:
        if s.n_elec and s.n_elec != 12: s.flags.append(f"nonstandard_{s.n_elec}e")
        if s.rho_med > 2000: s.flags.append("EXCLUDE kohm_regime")     # May–Jun IWST instrument regime
        if s.diam_cm > 60: s.flags.append("EXCLUDE implausible_diameter")
        if "105139" in s.stamp: s.flags.append("known_model_image_mismatch")

    if cache:
        json.dump([{k: v for k, v in asdict(s).items() if k != "_root"} for s in surveys], open(cache, "w"), indent=1)
    return surveys


# --------------------------------------------------------------------------
def electrode_positions(mesh: Mesh, n_elec: int = 12, start_angle: float = np.pi/2, clockwise: bool = True):
    """Approximate electrode ring: equally spaced on the equivalent circle.
    NOTE: PICUS numbers electrodes clockwise from the top (electrode 1 at north) — assumption,
    to be validated against the rendered tomogram's electrode labels."""
    c, r = mesh.centre, mesh.radius
    k = np.arange(n_elec)
    ang = start_angle + (-1 if clockwise else 1) * 2*np.pi*k/n_elec
    return np.stack([c[0] + r*np.cos(ang), c[1] + r*np.sin(ang)], 1)


def rasterize(mesh: Mesh, n: int = 64, log_scale: bool = True):
    """Sample the piecewise-constant triangle field onto an n×n grid over the unit disc
    (coords normalised by centre/radius). Returns (grid, mask). Outside-trunk cells = NaN."""
    from matplotlib.path import Path  # cheap point-in-triangle via barycentric below instead
    c, r = mesh.centre, mesh.radius
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X.ravel()*r + c[0], Y.ravel()*r + c[1]], 1)      # (n*n,2) world coords
    grid = np.full(P.shape[0], np.nan)
    tri = mesh.tri
    # barycentric test, vectorised per triangle (T ~ 450, n*n ~ 4096 -> fine)
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    d = (p1[:, 1]-p2[:, 1])*(p0[:, 0]-p2[:, 0]) + (p2[:, 0]-p1[:, 0])*(p0[:, 1]-p2[:, 1])
    for t in range(len(tri)):
        if d[t] == 0: continue
        l1 = ((p1[t, 1]-p2[t, 1])*(P[:, 0]-p2[t, 0]) + (p2[t, 0]-p1[t, 0])*(P[:, 1]-p2[t, 1])) / d[t]
        l2 = ((p2[t, 1]-p0[t, 1])*(P[:, 0]-p2[t, 0]) + (p0[t, 0]-p2[t, 0])*(P[:, 1]-p2[t, 1])) / d[t]
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        grid[inside] = mesh.rho[t]
    grid = grid.reshape(n, n)
    mask = ~np.isnan(grid)
    if log_scale:
        grid = np.log10(grid)
    return grid, mask


def summary(surveys: list[Survey]):
    from collections import Counter
    use = [s for s in surveys if s.usable]
    print(f"{len(surveys)} files | {sum(s.duplicate_of is None for s in surveys)} unique | {len(use)} usable 12-e")
    print("usable by cohort:", dict(Counter(s.cohort for s in use)))
    print("usable trees   :", dict(Counter(s.cohort for s in {s.tree: s for s in use}.values())))
    print("excluded reasons:", dict(Counter(f.split(':')[0] for s in surveys if s.duplicate_of is None for f in s.flags if f.startswith('EXCLUDE'))))


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    S = build_index(root, cache="index.json")
    summary(S)
