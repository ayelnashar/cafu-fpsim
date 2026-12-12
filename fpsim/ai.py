"""Deep-learning components (PyTorch, CPU).

1. PosNet: neural positioning model (3GPP Rel-19 AI/ML positioning, LMF-side model, Case 3b).
   Input = RSRP of EVERY cell in the network (inactive cells read as missing), so a new cell
   enters the model by fine-tuning rather than by changing the architecture.
   Lifecycle after a change: keep / retrain on the regenerated DB / fine-tune on the
   regenerated DB + pseudo-labelled MDT reports.

2. ResUNet: learned radio-map correction for new cells.  Inputs on a 10 m lattice: the twin's
   predicted RSRP map, building occupancy and height, and the sparse pseudo-labelled residuals
   (value + mask).  Output: the residual map (truth - twin).  Pretrained on SIMULATED cities that
   are disjoint from the evaluation cities (seeds 100+ versus 0-8).  This is a deterministic
   U-Net (conditional map completion), not a diffusion model.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .fingerprint import FingerprintDB

torch.set_num_threads(max(1, torch.get_num_threads()))
FILL, SCALE = -130.0, 40.0


# --------------------------------------------------------------------------------------------
# 1. Neural positioning model
# --------------------------------------------------------------------------------------------
class PosNet(nn.Module):
    def __init__(self, n_cells: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * n_cells, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                 nn.Linear(hidden // 2, 2))

    def forward(self, x):
        return self.net(x)


def featurize(rsrp: np.ndarray) -> torch.Tensor:
    m = np.isfinite(rsrp)
    v = np.where(m, (rsrp - FILL) / SCALE, 0.0)
    return torch.tensor(np.concatenate([v, m.astype(float)], 1), dtype=torch.float32)


def _augment(F: np.ndarray, rng, noise_db=3.0, offset_db=3.0, top_n=8, floor=-124.0):
    """UE-like reports from DB fingerprints: noise, a common offset, the top-n strongest."""
    r = F + rng.normal(0, noise_db, F.shape) + rng.normal(0, offset_db, (len(F), 1))
    r[r < floor] = np.nan
    filled = np.where(np.isnan(r), -np.inf, r)
    drop = np.argsort(-filled, axis=1)[:, top_n:]
    np.put_along_axis(r, drop, np.nan, axis=1)
    return r


class PositioningModel:
    """Wrapper: normalisation, training from a fingerprint DB, fine-tuning, prediction.

    head="class": classification over map tiles of `tile_m` (softmax), position = probability-
    weighted mean of the top-k tile centres.  head="regress": direct (x, y) regression."""

    def __init__(self, n_cells: int, extent: tuple, seed: int = 0, hidden: int = 512,
                 head: str = "class", tile_m: float = 20.0, topk: int = 5):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.head, self.tile, self.topk = head, tile_m, topk
        self.c = np.array(extent, float) / 2.0          # centre / scale of coordinates
        self.s = float(max(extent)) / 2.0
        self.nx = int(np.ceil(extent[0] / tile_m))
        self.ny = int(np.ceil(extent[1] / tile_m))
        self.net = PosNet(n_cells, hidden)
        if head == "class":
            self.net.net[-1] = nn.Linear(hidden // 2, self.nx * self.ny)
        jj, ii = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        self.centres = np.stack([(jj.ravel() + 0.5) * tile_m, (ii.ravel() + 0.5) * tile_m], 1)

    def _target(self, Y):
        if self.head == "class":
            j = np.clip((Y[:, 0] // self.tile).astype(int), 0, self.nx - 1)
            i = np.clip((Y[:, 1] // self.tile).astype(int), 0, self.ny - 1)
            return torch.tensor(i * self.nx + j, dtype=torch.long)
        return torch.tensor((Y - self.c) / self.s, dtype=torch.float32)

    def _loss(self, out, y):
        if self.head == "class":
            return Fnn.cross_entropy(out, y, label_smoothing=0.05)
        return Fnn.smooth_l1_loss(out, y, beta=0.05)

    def _fit(self, F, P, extra=None, epochs=25, lr=2e-3, batch=256, res_m=10.0):
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        n = len(F)
        for ep in range(epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                X = _augment(F[b], self.rng)
                Y = P[b] + self.rng.uniform(-res_m / 2, res_m / 2, (len(b), 2))
                if extra is not None:                       # pseudo-labelled real reports
                    Xr, Yr = extra
                    k = self.rng.integers(0, len(Xr), max(1, len(b) // 2))
                    X = np.concatenate([X, Xr[k]])
                    Y = np.concatenate([Y, Yr[k]])
                x = featurize(X)
                loss = self._loss(self.net(x), self._target(Y))
                opt.zero_grad()
                loss.backward()
                opt.step()
        return loss.item()

    def _see(self, db):
        k = db.known_cols
        self.known = k.copy() if getattr(self, "known", None) is None else (self.known | k)

    def train_db(self, db: FingerprintDB, epochs=25, res_m=10.0):
        self._see(db)
        F = np.where(np.isfinite(db.F), db.F, -200.0)        # -200 => removed by the floor
        return self._fit(F, db.pts, epochs=epochs, res_m=res_m)

    def finetune(self, db: FingerprintDB, reports=None, epochs=8, lr=5e-4, res_m=10.0):
        self._see(db)
        F = np.where(np.isfinite(db.F), db.F, -200.0)
        return self._fit(F, db.pts, extra=reports, epochs=epochs, lr=lr, res_m=res_m)

    def copy(self):
        import copy
        return copy.deepcopy(self)

    @torch.no_grad()
    def predict(self, rsrp: np.ndarray, nofix: bool = True) -> np.ndarray:
        """Only cells seen in the model's training data are used (as for kNN); a report with
        none of them gets no fix (NaN)."""
        known = getattr(self, "known", None)
        if known is not None:
            rsrp = np.where(known[None, :], rsrp, np.nan)
        self.net.eval()
        o = self.net(featurize(rsrp))
        self.net.train()
        if self.head == "class":
            p = torch.softmax(o, 1)
            v, i = p.topk(self.topk, 1)
            w = (v / v.sum(1, keepdim=True)).numpy()
            out = (w[..., None] * self.centres[i.numpy()]).sum(1)
        else:
            out = o.numpy() * self.s + self.c
        if nofix:
            out[~np.isfinite(rsrp).any(1)] = np.nan
        return out


# --------------------------------------------------------------------------------------------
# 2. U-Net radio-map correction
# --------------------------------------------------------------------------------------------
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.ReLU())


class ResUNet(nn.Module):
    """5 input channels -> 1 output channel; 4 resolution levels (receptive field ~ 300 m)."""

    def __init__(self, ch=(16, 32, 64, 96)):
        super().__init__()
        self.e1, self.e2 = _block(5, ch[0]), _block(ch[0], ch[1])
        self.e3, self.e4 = _block(ch[1], ch[2]), _block(ch[2], ch[3])
        self.u3 = nn.ConvTranspose2d(ch[3], ch[2], 2, 2)
        self.d3 = _block(2 * ch[2], ch[2])
        self.u2 = nn.ConvTranspose2d(ch[2], ch[1], 2, 2)
        self.d2 = _block(2 * ch[1], ch[1])
        self.u1 = nn.ConvTranspose2d(ch[1], ch[0], 2, 2)
        self.d1 = _block(2 * ch[0], ch[0])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(Fnn.max_pool2d(e1, 2))
        e3 = self.e3(Fnn.max_pool2d(e2, 2))
        e4 = self.e4(Fnn.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def unet_inputs(pred: np.ndarray, heights: np.ndarray, sparse_val: np.ndarray,
                sparse_mask: np.ndarray) -> np.ndarray:
    """[5, H, W] input tensor (all maps on the same 10 m lattice)."""
    return np.stack([(np.clip(pred, -140, -40) + 100.0) / 20.0, (heights > 0).astype(float),
                     np.clip(heights, 0, 80) / 50.0, np.where(sparse_mask, sparse_val / 10.0, 0.0),
                     sparse_mask.astype(float)]).astype(np.float32)


def _pad16(x):
    H, W = x.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    return Fnn.pad(x, (0, pw, 0, ph)), H, W


@torch.no_grad()
def unet_predict(model: ResUNet, inp: np.ndarray) -> np.ndarray:
    model.eval()
    x, H, W = _pad16(torch.tensor(inp)[None])
    y = model(x)[0, 0, :H, :W].numpy() * 10.0
    model.train()
    return y


def make_pretrain_set(seeds, res_m=10.0, pos_sigma_m=20.0, az_sigma_deg=5.0):
    """Simulated training maps: per city and cell, the twin's prediction for that cell treated
    as NEW (offset = median of the other cells), the truth map, buildings, a street mask."""
    from .network import hex_network
    from .propagation import PropagationModel
    from .scene import synthetic_city
    from .twin import DigitalTwin, cm_view
    out = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        sc = synthetic_city(seed=sd, res_m=res_m)
        net = hex_network(sc.size_xy, seed=sd)
        truth = PropagationModel(sc, seed=sd)
        allp = sc.grid_points(outdoor_only=False)
        street = sc.grid_points()
        T = truth.rsrp_matrix(net, street)
        db = FingerprintDB(street, np.where(T > -124, T, np.nan))
        tw = DigitalTwin(sc, cm_view(net, rng, pos_sigma_m, az_sigma_deg))
        tw.calibrate(db, [c.cell_id for c in net.cells], rng=rng)
        med = float(np.median(list(tw.c.values())))
        for c in net.cells:
            tw_c = tw.c.copy()
            tw.c[c.cell_id] = med
            pred = tw.predict(c.cell_id, allp).reshape(sc.ny, sc.nx)
            tw.c = tw_c
            tru = truth.rsrp(c, allp).reshape(sc.ny, sc.nx)
            mask = (sc.heights == 0) & (tru > -120)
            out.append((pred.astype(np.float16), sc.heights.astype(np.float16),
                        (tru - pred).astype(np.float16), mask))
    return out


def _sparse_obs(target, mask, rng, k_range=(30, 400), noise_db=3.0, pos_sigma_px=2.0):
    """Pseudo-labelled residual observations: values from jittered positions + noise."""
    ii, jj = np.where(mask)
    k = int(rng.integers(*k_range))
    s = rng.integers(0, len(ii), k)
    ti = np.clip(np.round(ii[s] + rng.normal(0, pos_sigma_px, k)).astype(int), 0, mask.shape[0] - 1)
    tj = np.clip(np.round(jj[s] + rng.normal(0, pos_sigma_px, k)).astype(int), 0, mask.shape[1] - 1)
    val = target[ii[s], jj[s]] + rng.normal(0, noise_db, k)
    sv = np.zeros(mask.shape, np.float32)
    sm = np.zeros(mask.shape, bool)
    cnt = np.zeros(mask.shape, np.float32)
    np.add.at(sv, (ti, tj), val)
    np.add.at(cnt, (ti, tj), 1)
    sm = cnt > 0
    sv[sm] /= cnt[sm]
    return sv, sm


def train_unet(data, epochs=30, crop=96, batch=12, lr=2e-3, seed=0, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ResUNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        idx = rng.permutation(len(data))
        tot = 0.0
        for s in range(0, len(idx), batch):
            X, Y, M = [], [], []
            for b in idx[s:s + batch]:
                pred, H, tgt, mask = (a.astype(np.float32) if a.dtype != bool else a for a in data[b])
                ny, nx = mask.shape
                i0, j0 = rng.integers(0, ny - crop + 1), rng.integers(0, nx - crop + 1)
                sl = (slice(i0, i0 + crop), slice(j0, j0 + crop))
                sv, sm = _sparse_obs(tgt[sl], mask[sl], rng) if mask[sl].sum() > 30 else \
                    (np.zeros((crop, crop), np.float32), np.zeros((crop, crop), bool))
                X.append(unet_inputs(pred[sl], H[sl], sv, sm))
                Y.append(tgt[sl] / 10.0)
                M.append(mask[sl])
            x = torch.tensor(np.stack(X))
            y = torch.tensor(np.stack(Y))[:, None]
            m = torch.tensor(np.stack(M))[:, None].float()
            loss = (Fnn.smooth_l1_loss(model(x), y, reduction="none", beta=0.3) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        if log:
            log(f"epoch {ep} loss {tot:.3f}")
    return model


def unet_correction(model: ResUNet, twin, cid: int, scene, pts_obs: np.ndarray, resid: np.ndarray,
                    out_pts: np.ndarray, res_m: float = 10.0) -> np.ndarray:
    """Residual correction at out_pts for cell cid, from pseudo-labelled residuals.
    Works on any scene: the maps are rebuilt on a 10 m lattice covering it."""
    W, H = scene.size_xy
    nx, ny = int(round(W / res_m)), int(round(H / res_m))
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    lat = np.stack([scene.origin[0] + (jj.ravel() + 0.5) * res_m,
                    scene.origin[1] + (ii.ravel() + 0.5) * res_m], 1)
    pred = np.concatenate([twin.predict(cid, lat[s:s + 4000])
                           for s in range(0, len(lat), 4000)]).reshape(ny, nx)
    hts = scene.height_at(lat).reshape(ny, nx)
    oj = np.clip(((pts_obs[:, 0] - scene.origin[0]) / res_m).astype(int), 0, nx - 1)
    oi = np.clip(((pts_obs[:, 1] - scene.origin[1]) / res_m).astype(int), 0, ny - 1)
    sv = np.zeros((ny, nx), np.float32)
    cnt = np.zeros((ny, nx), np.float32)
    np.add.at(sv, (oi, oj), resid)
    np.add.at(cnt, (oi, oj), 1)
    sm = cnt > 0
    sv[sm] /= cnt[sm]
    corr = unet_predict(model, unet_inputs(pred, hts, sv, sm))
    qj = np.clip(((out_pts[:, 0] - scene.origin[0]) / res_m).astype(int), 0, nx - 1)
    qi = np.clip(((out_pts[:, 1] - scene.origin[1]) / res_m).astype(int), 0, ny - 1)
    return corr[qi, qj]
