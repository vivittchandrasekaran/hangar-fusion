"""Point-cloud registration.

* icp(): point-to-plane Gauss-Newton ICP with a Gaussian pose prior, Huber
  weights and acceptance gating. Returns the correction, its information
  matrix (J^T W J) and quality statistics.
* PoseGraph: global refinement of all Zivid captures. Nodes are small world
  frame corrections delta_i = (omega, v) about a reference point; factors are
  the crane-sensor prior on every capture and pairwise ICP constraints between
  overlapping captures, weighted by their ICP information. Solved as one
  sparse linear least-squares problem.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from common.geometry import make_T, so3_exp


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def delta_T(d, c):
    """Rigid transform for correction d = (omega, v) about reference point c."""
    R = so3_exp(d[:3])
    return make_T(R, c + d[3:] - R @ c)


def normals_from_grid(P):
    """Normals of an organised (H, W, 3) cloud from neighbouring pixels (NaN where invalid)."""
    dx = P[1:-1, 2:] - P[1:-1, :-2]
    dy = P[2:, 1:-1] - P[:-2, 1:-1]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    out = np.full(P.shape, np.nan, np.float32)
    out[1:-1, 1:-1] = n
    return out


def estimate_normals(pts, k=10):
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=min(k, len(pts)))
    nb = pts[idx] - pts[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(C)
    return v[:, :, 0], w[:, 0] / (w.sum(1) + 1e-12)


def icp(src, tgt, tgt_n, c, prior_info=None, max_corr=0.03, iters=15, tree=None, sigma=0.002):
    """Align src (world points, current estimate) to tgt. Returns (delta, info, stats).

    delta is the correction about c such that delta_T(delta, c) @ src ~ tgt.
    """
    tree = cKDTree(tgt) if tree is None else tree
    d = np.zeros(6)
    P0 = np.zeros((6, 6)) if prior_info is None else prior_info
    stats = {"ok": False, "n": 0, "rms": np.inf}
    corr = max_corr
    H = P0
    for it in range(iters):
        T = delta_T(d, c)
        s = src @ T[:3, :3].T + T[:3, 3]
        dist, j = tree.query(s, distance_upper_bound=corr)
        m = np.isfinite(dist)
        if m.sum() < 30:
            return d, np.zeros((6, 6)), stats
        q, n, p = tgt[j[m]], tgt_n[j[m]], s[m]
        r = np.einsum("ij,ij->i", n, p - q)
        # d(n.(R p + t))/d(omega, v) about c
        J = np.concatenate([np.cross(p - c, n), n], 1)
        a = np.abs(r)
        k = 1.5 * sigma
        w = np.where(a < k, 1.0, k / np.maximum(a, 1e-12)) / sigma ** 2
        H = J.T @ (J * w[:, None]) + P0
        g = J.T @ (w * r) + P0 @ d
        step = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        d = d + step
        corr = max(corr * 0.7, 4 * sigma)
        stats = {"ok": True, "n": int(m.sum()), "rms": float(np.sqrt(np.mean(r ** 2))),
                 "inlier_frac": float(m.mean())}
        if np.linalg.norm(step[:3]) < 1e-6 and np.linalg.norm(step[3:]) < 1e-5:
            break
    return d, H - P0, stats


class PoseGraph:
    def __init__(self, center, prior_sigma):
        """prior_sigma: 6-vector (rot rad x3, trans m x3) of the sensor-derived pose prior."""
        self.c = np.asarray(center, float)
        self.prior = np.diag(1.0 / np.asarray(prior_sigma) ** 2)
        self.n = 0
        self.priors = []         # per-node prior information, expressed about the graph centre
        self.edges = []          # (i, j, xi, info)

    def add_node(self, node_center):
        """The sensor prior is defined about the capture's own centre; re-express it about c.

        delta_c = A delta_local with A = [[I, 0], [[ci - c]x, I]].
        """
        Ainv = np.eye(6)
        Ainv[3:, :3] = -skew(np.asarray(node_center, float) - self.c)
        self.priors.append(Ainv.T @ self.prior @ Ainv)
        self.n += 1
        return self.n - 1

    def add_edge(self, i, j, xi, info):
        self.edges.append((i, j, np.asarray(xi), np.asarray(info)))

    def solve(self):
        """Minimise sum_i |d_i|^2_prior + sum_ij |(d_i - d_j) - xi_ij|^2_info."""
        N = 6 * self.n
        rows, cols, vals = [], [], []
        b = np.zeros(N)

        def add_block(r0, c0, B):
            ii, jj = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
            rows.append((r0 + ii).ravel())
            cols.append((c0 + jj).ravel())
            vals.append(B.ravel())

        for i in range(self.n):
            add_block(6 * i, 6 * i, self.priors[i])
        for i, j, xi, W in self.edges:
            add_block(6 * i, 6 * i, W)
            add_block(6 * j, 6 * j, W)
            add_block(6 * i, 6 * j, -W)
            add_block(6 * j, 6 * i, -W)
            b[6 * i:6 * i + 6] += W @ xi
            b[6 * j:6 * j + 6] -= W @ xi
        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
        x = spsolve(A, b)
        return x.reshape(self.n, 6)
