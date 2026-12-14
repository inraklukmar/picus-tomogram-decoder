"""
fem2d.py — minimal P1 finite-element solver for  ∇·(σ ∇V) = I δ(A) − I δ(B)  on the trunk cross-section,
homogeneous Neumann boundary (no current leaves the trunk), potential gauged to zero mean.

numpy/scipy backend only (solve_numpy, and the 2.5-D solver forward_R_25d used in Paper 2).

Mesh = (verts (N,2), tris (T,3)) — the PICUS .model mesh itself, or any triangulation.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def element_matrices(verts: np.ndarray, tris: np.ndarray):
    """Per-triangle stiffness template K_e/σ_e  (T,3,3) and areas (T,)."""
    p = verts[tris]                                   # (T,3,2)
    x, y = p[:, :, 0], p[:, :, 1]
    b = np.stack([y[:, 1]-y[:, 2], y[:, 2]-y[:, 0], y[:, 0]-y[:, 1]], 1)   # (T,3)
    c = np.stack([x[:, 2]-x[:, 1], x[:, 0]-x[:, 2], x[:, 1]-x[:, 0]], 1)
    area = 0.5 * (x[:, 0]*b[:, 0] + x[:, 1]*b[:, 1] + x[:, 2]*b[:, 2])
    area = np.abs(area)
    Ke = (b[:, :, None]*b[:, None, :] + c[:, :, None]*c[:, None, :]) / (4*area[:, None, None])
    return Ke, area


def assemble(verts, tris, sigma, Ke=None):
    if Ke is None: Ke, _ = element_matrices(verts, tris)
    T = len(tris); N = len(verts)
    K = Ke * sigma[:, None, None]
    rows = np.repeat(tris, 3, axis=1).ravel()          # i index
    cols = np.tile(tris, (1, 3)).ravel()               # j index
    A = sp.coo_matrix((K.ravel(), (rows, cols)), shape=(N, N)).tocsr()
    return A


def solve_numpy(verts, tris, sigma, sources: np.ndarray, Ke=None):
    """sources: (S,N) right-hand sides (unit current in at A, out at B).  Returns V (S,N), mean-zero gauge."""
    N = len(verts)
    A = assemble(verts, tris, sigma, Ke)
    # gauge: append constraint sum(V)=0 via bordered system
    one = np.ones((N, 1))
    Ab = sp.bmat([[A, sp.csr_matrix(one)], [sp.csr_matrix(one.T), None]]).tocsc()
    rhs = np.concatenate([sources.T, np.zeros((1, sources.shape[0]))], 0)
    sol = spla.splu(Ab).solve(rhs)
    return sol[:N].T


def quadrupole_rhs(N, A, B, elec_nodes):
    """Unit-current sources for quadrupoles with injection A→B. A,B are 1-based electrode ids."""
    S = np.zeros((len(A), N))
    S[np.arange(len(A)), elec_nodes[A-1]] = 1.0
    S[np.arange(len(A)), elec_nodes[B-1]] -= 1.0
    return S


def forward_R(verts, tris, sigma, log, elec_nodes, Ke=None):
    """Predicted transfer resistance R = (V_M − V_N)/I for each quadrupole of the log (I = 1)."""
    # solve once per unique injection pair
    pairs = {}
    for a, b in zip(log.A, log.B): pairs.setdefault((a, b), None)
    keys = np.array(list(pairs))
    S = quadrupole_rhs(len(verts), keys[:, 0], keys[:, 1], elec_nodes)
    V = solve_numpy(verts, tris, sigma, S, Ke)
    idx = {k: i for i, k in enumerate(map(tuple, keys))}
    R = np.empty(len(log.A))
    for q in range(len(log.A)):
        v = V[idx[(log.A[q], log.B[q])]]
        R[q] = v[elec_nodes[log.M[q]-1]] - v[elec_nodes[log.N[q]-1]]
    return R


# ---------------------------------------------------------------- electrodes on the mesh
def boundary_nodes(tris):
    import collections
    e = collections.Counter()
    for t in tris:
        for a, b in ((0, 1), (1, 2), (2, 0)): e[tuple(sorted((t[a], t[b])))] += 1
    return np.array(sorted({n for ed, c in e.items() if c == 1 for n in ed}))


def electrode_nodes(verts, tris, centre, n_elec=12, start_deg=90.0, clockwise=True):
    """Boundary node nearest each ideal ring angle. Electrode 1 at start_deg, numbered cw/ccw."""
    bn = boundary_nodes(tris)
    ang = np.degrees(np.arctan2(verts[bn, 1]-centre[1], verts[bn, 0]-centre[0])) % 360
    out = []
    for k in range(n_elec):
        target = (start_deg + (-1 if clockwise else 1) * 360*k/n_elec) % 360
        dd = np.abs((ang - target + 180) % 360 - 180)
        out.append(bn[np.argmin(dd)])
    return np.array(out)


# ---------------------------------------------------------------- 2.5D (point electrodes on a long cylinder)
def mass_matrix(verts, tris, area=None):
    if area is None: _, area = element_matrices(verts, tris)
    Me = np.tile(np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0, (len(tris), 1, 1)) * area[:, None, None]
    rows = np.repeat(tris, 3, axis=1).ravel(); cols = np.tile(tris, (1, 3)).ravel()
    return sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(len(verts), len(verts))).tocsr(), Me


def wavenumbers(radius, n=32, kmin_r=0.02, kmax_r=200.0):
    """log-spaced wavenumbers and weights for V(z=0) = (1/π) ∫ Ṽ(k) dk.
    (Fourier-cosine in z: the point source δ(z) transforms to 1/2, inverse transform carries 2/π → net 1/π.
    With this factor the FEM reproduces measured V/I from PiCUS model files to a median ratio near 1.)"""
    k = np.geomspace(kmin_r/radius, kmax_r/radius, n)
    w = np.gradient(k)                       # trapezoid-like weights on the non-uniform grid
    return k, w / np.pi


def solve_25d_numpy(verts, tris, sigma, sources, radius, Ke=None, Me=None, nk=32):
    """3D potential at z=0 for point sources, cylinder assumed infinite in z. Returns (S,N)."""
    if Ke is None: Ke, area = element_matrices(verts, tris)
    else: _, area = element_matrices(verts, tris)
    N = len(verts)
    K = assemble(verts, tris, sigma, Ke)
    M, _ = mass_matrix(verts, tris, area)
    # σ-weighted mass matrix (k² σ Ṽ term)
    Ms = assemble(verts, tris, sigma, np.tile(np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0, (len(tris), 1, 1)) * area[:, None, None])
    ks, w = wavenumbers(radius, nk)
    V = np.zeros((sources.shape[0], N))
    for k, wk in zip(ks, w):
        A = (K + k*k*Ms).tocsc()
        V += wk * spla.splu(A).solve(sources.T).T
    return V


def forward_R_25d(verts, tris, sigma, log, elec_nodes, radius, nk=32):
    pairs = sorted({(a, b) for a, b in zip(log.A, log.B)})
    keys = np.array(pairs)
    S = quadrupole_rhs(len(verts), keys[:, 0], keys[:, 1], elec_nodes)
    V = solve_25d_numpy(verts, tris, sigma, S, radius, nk=nk)
    idx = {k: i for i, k in enumerate(pairs)}
    R = np.empty(len(log.A))
    for q in range(len(log.A)):
        v = V[idx[(log.A[q], log.B[q])]]
        R[q] = v[elec_nodes[log.M[q]-1]] - v[elec_nodes[log.N[q]-1]]
    return R
