"""Site corrections applied before every BatchNorm layer.

For each channel, the per-site shift and log-scale are estimated from class-by-site cell statistics with a linear
operator built from the training design, and removed before a shared BatchNorm:
  graph   weighted least squares on the class-site graph (requires a connected design)
  anchor  mean of the anchor class at each site
  site    mean of all samples of the site
At a site absent from training, the shift is estimated from the test batch using a class prior.
"""
import numpy as np
import torch
import torch.nn as nn


class NotEstimable(Exception):
    pass


class Ctx:
    """Site and class of the current batch, class prior and calibration flag."""
    site = None
    cls = None
    prior = None
    calibrating = False


def components(counts):
    K, S = counts.shape
    parent = list(range(K + S))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for c, d in np.argwhere(counts > 0):
        parent[find(c)] = find(K + d)
    used = [v for v in range(K + S) if (v < K and counts[v].sum() > 0) or (v >= K and counts[:, v - K].sum() > 0)]
    return len({find(v) for v in used})


def site_operator(counts, mode="graph", anchor=None):
    """Maps from cell values (E,) to site effects (S,) and class effects (K,); counts is (K, S)."""
    counts = np.asarray(counts, dtype=float)
    K, S = counts.shape
    cells = np.argwhere(counts > 0)
    E = len(cells)
    n = counts[cells[:, 0], cells[:, 1]]
    present = counts.sum(0) > 0
    if mode == "graph":
        if components(counts) != 1:
            raise NotEstimable("class-site graph is not connected")
        X = np.zeros((E, K + S))
        X[np.arange(E), cells[:, 0]] = 1.0
        X[np.arange(E), K + cells[:, 1]] = 1.0
        P = np.linalg.pinv(X.T @ (n[:, None] * X)) @ (X.T * n[None, :])
        Pdel = P[K:]
    elif mode == "anchor":
        if anchor is None or (counts[anchor][present] == 0).any():
            raise NotEstimable("anchor class missing at a site")
        Pdel = np.zeros((S, E))
        for e, (c, d) in enumerate(cells):
            if c == anchor:
                Pdel[d, e] = 1.0
    elif mode == "site":
        Pdel = np.zeros((S, E))
        tot = counts.sum(0)
        for e, (c, d) in enumerate(cells):
            Pdel[d, e] = n[e] / tot[d]
    else:
        raise ValueError(mode)
    w = counts.sum(0) / counts.sum()
    Pdel = Pdel - (w @ Pdel)[None, :]
    Pmu = np.zeros((K, E))
    for e, (c, d) in enumerate(cells):
        Pmu[c, e] += n[e] / counts[c].sum()
        Pmu[c] -= n[e] / counts[c].sum() * Pdel[d]
    cell_of = -np.ones((K, S), dtype=np.int64)
    cell_of[cells[:, 0], cells[:, 1]] = np.arange(E)
    return Pdel, Pmu, cell_of


class GSN(nn.Module):
    def __init__(self, bn, Pdel, Pmu, cell_of, k0=8.0, momentum=0.05, eps=1e-5):
        super().__init__()
        C = bn.num_features
        self.bn = bn
        self.register_buffer("Pdel", torch.tensor(Pdel, dtype=torch.float32))
        self.register_buffer("Pmu", torch.tensor(Pmu, dtype=torch.float32))
        self.register_buffer("cell_of", torch.tensor(cell_of, dtype=torch.long))
        E = Pdel.shape[1]
        self.register_buffer("run_m", torch.zeros(E, C))
        self.register_buffer("run_lv", torch.zeros(E, C))
        self.register_buffer("n_calib", torch.zeros(E))
        self.k0, self.momentum, self.eps = k0, momentum, eps
        self.S = Pdel.shape[0]

    def _cell_stats(self, x, e):
        E = self.run_m.shape[0]
        s = x.mean(dim=(2, 3))
        q = (x * x).mean(dim=(2, 3))
        cnt = torch.zeros(E, device=x.device).index_add_(0, e, torch.ones_like(e, dtype=x.dtype))
        sm = torch.zeros(E, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, e, s)
        sq = torch.zeros(E, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, e, q)
        c1 = cnt.clamp(min=1)[:, None]
        bm = sm / c1
        bv = (sq / c1 - bm * bm).clamp(min=self.eps)
        return cnt, bm, torch.log(bv)

    def forward(self, x):
        site = Ctx.site
        if self.training or Ctx.calibrating:
            e = self.cell_of[Ctx.cls, site]
            cnt, bm, blv = self._cell_stats(x, e)
            seen = cnt > 0
            with torch.no_grad():
                if Ctx.calibrating:
                    tot = self.n_calib + cnt
                    a = torch.where(seen, cnt / tot.clamp(min=1), torch.zeros_like(cnt))[:, None]
                    self.run_m.mul_(1 - a).add_(a * bm.detach())
                    self.run_lv.mul_(1 - a).add_(a * blv.detach())
                    self.n_calib.copy_(tot)
                else:
                    a = torch.where(seen, torch.full_like(cnt, self.momentum), torch.zeros_like(cnt))[:, None]
                    self.run_m.mul_(1 - a).add_(a * bm.detach())
                    self.run_lv.mul_(1 - a).add_(a * blv.detach())
            lam = (cnt / (cnt + self.k0))[:, None]
            m = lam * bm + (1 - lam) * self.run_m
            lv = lam * blv + (1 - lam) * self.run_lv
            delta = self.Pdel @ m
            gam = self.Pdel @ lv
            d_s, g_s = delta[site], gam[site]
        else:
            delta = self.Pdel @ self.run_m
            gam = self.Pdel @ self.run_lv
            unseen = site >= self.S
            sc = site.clamp(max=self.S - 1)
            d_s, g_s = delta[sc], gam[sc]
            if bool(unseen.any()):
                mu = self.Pmu @ self.run_m
                kap = self.Pmu @ self.run_lv
                pi = Ctx.prior.to(x.device)
                xu = x[unseen]
                bmean = xu.mean(dim=(0, 2, 3))
                bvar = xu.var(dim=(0, 2, 3), unbiased=False)
                mbar = pi @ mu
                between = pi @ ((mu - mbar) ** 2)
                d_new = bmean - mbar
                g_new = torch.log((bvar - between).clamp(min=self.eps)) - pi @ kap
                d_s = torch.where(unseen[:, None], d_new[None, :], d_s)
                g_s = torch.where(unseen[:, None], g_new[None, :], g_s)
        xc = (x - d_s[:, :, None, None]) * torch.exp(-0.5 * g_s)[:, :, None, None]
        return self.bn(xc)


def attach_gsn(model, counts, mode="graph", anchor=None, **kw):
    """Wrap every BatchNorm2d of model in a site-correction layer."""
    Pdel, Pmu, cell_of = site_operator(counts, mode, anchor)

    def rec(mod):
        for name, ch in mod.named_children():
            if isinstance(ch, nn.BatchNorm2d):
                setattr(mod, name, GSN(ch, Pdel, Pmu, cell_of, **kw))
            else:
                rec(ch)

    rec(model)
    return model


def gsn_layers(model):
    return [m for m in model.modules() if isinstance(m, GSN)]
