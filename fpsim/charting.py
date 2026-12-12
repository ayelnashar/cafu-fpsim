"""Channel charting from SSB beam-level RSRP and MDT timestamps (SIMULATED features).

Features: each cell transmits n_beams SSB beams across its sector; a report carries the beam
RSRP of its reported cells.  Chart: dissimilarity-based channel charting (Isomap geodesics on a
kNN graph whose edges are feature distances, tightened by time adjacency inside MDT tracks),
then an affine alignment to real-world coordinates with a few anchors.

Role in the framework: an independent pseudo-position source for the verification gate,
because it does not read the fingerprint columns being verified.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.manifold import MDS
from sklearn.neighbors import NearestNeighbors


def beam_rsrp(cell_rsrp: np.ndarray, net, pts: np.ndarray, n_beams: int = 8,
              span_deg: float = 120.0, hpbw_deg: float = 15.0, rng=None,
              noise_db: float = 2.0) -> np.ndarray:
    """[N, C*n_beams] beam RSRP derived from (noisy, reported) cell RSRP and beam patterns."""
    rng = rng or np.random.default_rng(0)
    N, C = cell_rsrp.shape
    out = np.full((N, C * n_beams), np.nan)
    offs = np.linspace(-span_deg / 2, span_deg / 2, n_beams)
    for c in range(C):
        ok = np.isfinite(cell_rsrp[:, c])
        if not ok.any():
            continue
        cell = net.cells[c]
        phi = np.degrees(np.arctan2(pts[ok, 1] - cell.y, pts[ok, 0] - cell.x)) - cell.az_deg
        phi = (phi + 180) % 360 - 180
        g = -np.minimum(12 * ((phi[:, None] - offs[None, :]) / hpbw_deg) ** 2, 20.0)
        g = g - g.max(1, keepdims=True)                  # beam gains relative to the best beam
        out[ok, c * n_beams:(c + 1) * n_beams] = (cell_rsrp[ok, c][:, None] + g
                                                  + rng.normal(0, noise_db, g.shape))
    return out


def chart(features: np.ndarray, track_id=None, t_s=None, k: int = 12, v_mps: float = 5.0,
          fill: float = -135.0, dim: int = 2, seed: int = 0) -> np.ndarray:
    """2D channel chart.  Feature distance = RMS dB difference (NaN filled at `fill`).
    For consecutive reports of one track the edge length is min(feature, scaled time gap)."""
    X = np.where(np.isfinite(features), features, fill)
    X = X - X.mean(0)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    rows = np.repeat(np.arange(len(X)), k)
    W = csr_matrix((dist[:, 1:].ravel(), (rows, idx[:, 1:].ravel())), shape=(len(X), len(X)))
    if track_id is not None:
        scale = np.median(dist[:, 1])                    # feature units per neighbour hop
        r, c, w = [], [], []
        for tid in np.unique(track_id[track_id >= 0]):
            ii = np.where(track_id == tid)[0]
            ii = ii[np.argsort(t_s[ii])]
            for a, b in zip(ii[:-1], ii[1:]):
                r.append(a); c.append(b)
                w.append(min(np.linalg.norm(X[a] - X[b]), scale * max(1.0, v_mps * (t_s[b] - t_s[a]) / 20.0)))
        W = W.maximum(csr_matrix((w, (r, c)), shape=W.shape))
    W = W.maximum(W.T)
    G = shortest_path(W, directed=False)
    fin = np.isfinite(G)
    G[~fin] = G[fin].max() * 1.5
    return MDS(n_components=dim, dissimilarity="precomputed", random_state=seed,
               n_init=1, max_iter=200, normalized_stress="auto").fit_transform(G)


def align(emb: np.ndarray, anchor_idx: np.ndarray, anchor_pos: np.ndarray, rng=None,
          iters: int = 200, inlier_m: float = 60.0) -> np.ndarray:
    """RANSAC affine map chart -> world from noisy anchors; refit on inliers."""
    rng = rng or np.random.default_rng(0)
    A = np.c_[emb[anchor_idx], np.ones(len(anchor_idx))]
    best, best_in = None, -1
    for _ in range(iters):
        s = rng.choice(len(anchor_idx), 3, replace=False)
        try:
            T = np.linalg.lstsq(A[s], anchor_pos[s], rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        inl = np.linalg.norm(A @ T - anchor_pos, axis=1) < inlier_m
        if inl.sum() > best_in:
            best, best_in = inl, inl.sum()
    T = np.linalg.lstsq(A[best], anchor_pos[best], rcond=None)[0]
    return np.c_[emb, np.ones(len(emb))] @ T
