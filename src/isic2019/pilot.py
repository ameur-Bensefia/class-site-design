"""End-to-end training on the ISIC 2019 class-site design (Table 5 and Supplementary Table S8).

Experiments: natural (all training cells), star (anchor class at every site, other classes at one site),
chain (sites linked through different shared classes) and loso (each site held out in turn).
Results are appended to results_<exp>.jsonl; completed runs are skipped when a run is restarted.

  python pilot.py --exp natural --reps 3
  python pilot.py --exp star --bridges 50,-1 --reps 3
  python pilot.py --exp loso --reps 1 --methods erm,balanced,dann,sitenorm,gsn,gsn_bal
  python pilot.py --synthetic --exp chain --reps 2 --max_epochs 25
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from gsn_layers import Ctx, NotEstimable, attach_gsn, gsn_layers

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="natural", choices=["natural", "star", "chain", "loso"])
ap.add_argument("--methods", default="erm,balanced,groupdro,dann,sitenorm,anchornorm,gsn,gsn_bal")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--rep0", type=int, default=0)
ap.add_argument("--bridges", default="-1")
ap.add_argument("--anchor", default="NV")
ap.add_argument("--manifest", default="isic_manifest.csv")
ap.add_argument("--cache", default="isic224.npy")
ap.add_argument("--arch", default="resnet18")
ap.add_argument("--pretrained", type=int, default=1)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--max_epochs", type=int, default=8)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 = training size / batch")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--min_test", type=int, default=10, help="minimum positives for a test AUC")
ap.add_argument("--min_home", type=int, default=30)
ap.add_argument("--out", default="")
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--device", default="")
args = ap.parse_args()

DEV = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                   "mps" if torch.backends.mps.is_available() else "cpu"))
OUT = args.out or f"results_{args.exp}{'_synth' if args.synthetic else ''}.jsonl"


def synthetic(n_per_cell=150, K=4, S=3, size=32, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    pats = [np.sin(2 * np.pi * (f * xx + g * yy)) for f, g in [(3, 0), (0, 3), (2, 2), (2, -2), (4, 1)][:K]]
    tint = rng.normal(0, 0.6, size=(S, 3))
    gain = np.exp(rng.normal(0, 0.4, size=S))
    imgs, Y, Sx, G = [], [], [], []
    g = 0
    for c in range(K):
        for d in range(S):
            for _ in range(n_per_cell):
                base = 0.35 * pats[c][..., None] + rng.normal(0, 0.5, size=(size, size, 3))
                im = 0.5 + 0.15 * (gain[d] * base + tint[d])
                imgs.append(np.clip(im * 255, 0, 255).astype(np.uint8))
                Y.append(c); Sx.append(d); G.append(g); g += 1
    names = ["NV"] + [f"C{c}" for c in range(1, K)]
    return np.stack(imgs), np.array(Y), np.array(Sx), np.array(G), names, [f"site{d}" for d in range(S)]


if args.synthetic:
    IMGS, Y, SITE, GRP, CLASSES, SITES = synthetic()
else:
    import pandas as pd
    man = pd.read_csv(args.manifest)
    IMGS = np.load(args.cache, mmap_mode="r")
    assert len(IMGS) == len(man)
    Y, SITE = man["label"].to_numpy(), man["site"].to_numpy()
    GRP = pd.factorize(man["group"])[0]
    CLASSES = list(man.sort_values("label").drop_duplicates("label")["label_name"])
    SITES = list(man.sort_values("site").drop_duplicates("site")["site_name"])
K, S = len(CLASSES), len(SITES)
ANCHOR = CLASSES.index(args.anchor)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def to_tensor(idx, augment=False):
    x = torch.from_numpy(np.ascontiguousarray(IMGS[idx])).to(DEV)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    if augment:
        if np.random.rand() < 0.5:
            x = x.flip(3)
        if np.random.rand() < 0.5:
            x = x.flip(2)
        k = np.random.randint(4)
        if k:
            x = torch.rot90(x, k, dims=(2, 3))
    return (x - MEAN) / STD


def group_split(rng, frac_test=0.3):
    te = np.zeros(len(Y), bool)
    for d in range(S):
        g = np.unique(GRP[SITE == d])
        pick = rng.choice(g, int(round(frac_test * len(g))), replace=False)
        te |= (SITE == d) & np.isin(GRP, pick)
    return ~te, te


def design(rep, exp, bridge):
    rng = np.random.default_rng(1000 + rep)
    tr, te = group_split(rng)
    withheld = []
    test_site = SITE.copy()
    if exp == "natural":
        pass
    elif exp == "loso":
        d0 = bridge
        tr = tr & (SITE != d0)
        te = SITE == d0
        test_site = np.where(SITE == d0, S, SITE)
    elif exp == "star":
        keep = np.zeros(len(Y), bool)
        for d in range(S):
            a = np.where(tr & (Y == ANCHOR) & (SITE == d))[0]
            if bridge >= 0 and len(a) > bridge:
                a = rng.choice(a, bridge, replace=False)
            keep[a] = True
        for c in range(K):
            if c == ANCHOR:
                continue
            cand = [d for d in range(S) if (tr & (Y == c) & (SITE == d)).sum() >= args.min_home]
            if not cand:
                continue
            h = rng.choice(cand)
            keep |= tr & (Y == c) & (SITE == h)
            withheld += [(c, d) for d in range(S) if d != h]
        tr = keep
    elif exp == "chain":
        order = list(rng.permutation(S))
        used, keep = set(), np.zeros(len(Y), bool)
        for a, b in zip(order[:-1], order[1:]):
            ok = [c for c in range(K) if c not in used and
                  min((tr & (Y == c) & (SITE == a)).sum(), (tr & (Y == c) & (SITE == b)).sum()) >= args.min_home]
            if not ok:
                raise NotEstimable("no class links two consecutive sites")
            c = int(rng.choice(ok))
            used.add(c)
            keep |= tr & (Y == c) & np.isin(SITE, [a, b])
            withheld += [(c, d) for d in range(S) if d not in (a, b)]
        for c in range(K):
            if c in used:
                continue
            cand = [d for d in range(S) if (tr & (Y == c) & (SITE == d)).sum() >= args.min_home]
            if not cand:
                continue
            h = rng.choice(cand)
            keep |= tr & (Y == c) & (SITE == h)
            withheld += [(c, d) for d in range(S) if d != h]
        tr = keep
    return np.where(tr)[0], np.where(te)[0], test_site, withheld


def unit_counts(idx):
    cnt = np.zeros((K, S))
    for c in range(K):
        for d in range(S):
            m = idx[(Y[idx] == c) & (SITE[idx] == d)]
            cnt[c, d] = len(np.unique(GRP[m]))
    return cnt


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def backbone():
    import torchvision
    if args.synthetic:
        f = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return f, 32
    if args.arch == "resnet50":
        f = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if args.pretrained else None)
        dim = 2048
    else:
        f = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if args.pretrained else None)
        dim = 512
    f.fc = nn.Identity()
    return f, dim


def make_net(method, counts):
    f, dim = backbone()
    if method in ("sitenorm", "anchornorm", "gsn", "gsn_bal"):
        mode = {"sitenorm": "site", "anchornorm": "anchor", "gsn": "graph", "gsn_bal": "graph"}[method]
        attach_gsn(f, counts, mode=mode, anchor=ANCHOR)
    net = nn.ModuleDict({"f": f, "head": nn.Linear(dim, K)})
    if method == "dann":
        net["adv"] = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, S))
    return net.to(DEV)


def forward(net, idx, sites, cls=None, augment=False):
    Ctx.site = torch.as_tensor(sites, device=DEV).long()
    Ctx.cls = None if cls is None else torch.as_tensor(cls, device=DEV).long()
    h = net["f"](to_tensor(idx, augment))
    return h, net["head"](h)


def cell_sampler(rng, idx):
    cells = {}
    for i in idx:
        cells.setdefault((Y[i], SITE[i]), []).append(i)
    cells = [np.array(v) for v in cells.values()]

    def draw(B):
        pick = rng.integers(len(cells), size=B)
        return np.array([cells[p][rng.integers(len(cells[p]))] for p in pick])
    return draw, len(cells)


def calibrate(net, idx, rng, n_batches=30):
    layers = gsn_layers(net)
    if not layers:
        return
    draw, _ = cell_sampler(rng, idx)
    net.train()
    Ctx.calibrating = True
    with torch.no_grad():
        for _ in range(2):
            for L in layers:
                L.n_calib.zero_()
            for _ in range(n_batches):
                b = draw(args.batch)
                forward(net, b, SITE[b], Y[b])
    Ctx.calibrating = False


def split_val(idx, rng, frac=0.1):
    g = np.unique(GRP[idx])
    vg = rng.choice(g, max(1, int(frac * len(g))), replace=False)
    v = np.isin(GRP[idx], vg)
    return idx[~v], idx[v]


def cell_weights(idx):
    key = Y[idx] * 1000 + SITE[idx]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    return w / w.mean()


def train(method, idx, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    fit, val = split_val(idx, rng)
    counts = unit_counts(fit)
    net = make_net(method, counts)
    calibrate(net, fit, rng)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    balanced = method in ("balanced", "groupdro", "gsn_bal", "anchornorm")
    draw, n_cells = cell_sampler(rng, fit)
    cnt = np.bincount(Y[fit], minlength=K).clip(1)
    cw = torch.tensor(len(fit) / (K * cnt) * (cnt > 1), dtype=torch.float32, device=DEV)
    cells = sorted({(Y[i], SITE[i]) for i in fit})
    cell_id = {c: j for j, c in enumerate(cells)}
    q = torch.ones(len(cells), device=DEV) / len(cells)
    vw = torch.tensor(cell_weights(val), dtype=torch.float32, device=DEV)
    steps = args.steps_per_epoch or max(1, len(fit) // args.batch)
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    total = steps * args.max_epochs
    it = 0
    for ep in range(1, args.max_epochs + 1):
        net.train()
        for _ in range(steps):
            b = draw(args.batch) if balanced else rng.choice(fit, args.batch, replace=False)
            yb = torch.as_tensor(Y[b], device=DEV).long()
            h, lg = forward(net, b, SITE[b], Y[b], augment=not args.synthetic)
            if balanced:
                per = F.cross_entropy(lg, yb, reduction="none")
                if method == "groupdro":
                    g = torch.as_tensor([cell_id[(Y[i], SITE[i])] for i in b], device=DEV)
                    gl = torch.zeros(len(cells), device=DEV).index_add_(0, g, per)
                    gc = torch.zeros(len(cells), device=DEV).index_add_(0, g, torch.ones_like(per)).clamp(min=1)
                    with torch.no_grad():
                        q = q * torch.exp(0.01 * gl / gc)
                        q = q / q.sum()
                    loss = (q * gl / gc).sum() * len(cells) / max(1, int((gc > 0).sum()))
                else:
                    loss = per.mean()
            else:
                loss = F.cross_entropy(lg, yb, weight=cw)
            if method == "dann":
                lam = 2.0 / (1 + np.exp(-10 * it / total)) - 1
                sl = net["adv"](GradReverse.apply(h, lam))
                loss = loss + F.cross_entropy(sl, torch.as_tensor(SITE[b], device=DEV).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
            it += 1
        net.eval()
        vl = 0.0
        with torch.no_grad():
            for k in range(0, len(val), 256):
                b = val[k:k + 256]
                _, lg = forward(net, b, SITE[b])
                vl += float((F.cross_entropy(lg, torch.as_tensor(Y[b], device=DEV).long(), reduction="none")
                             * vw[k:k + 256]).sum())
        vl /= len(val)
        if vl < best - 1e-4:
            best, best_state, best_ep, bad = vl, copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    net.best_epoch = best_ep
    net.train_prior = torch.tensor(np.bincount(Y[fit], minlength=K) / len(fit), dtype=torch.float32)
    return net


@torch.no_grad()
def predict(net, idx, sites, adabn=False):
    """Softmax scores, one site per batch."""
    Ctx.prior = net.train_prior
    out = np.zeros((len(idx), K), dtype=np.float32)
    if adabn:
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                m.momentum = 0.0
    for d in np.unique(sites):
        pos = np.where(sites == d)[0]
        for p in np.array_split(pos, int(np.ceil(len(pos) / 128))):
            _, lg = forward(net, idx[p], sites[p])
            out[p] = F.softmax(lg, 1).cpu().numpy()
    if adabn:
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                m.momentum = 0.1
    return out


def auc_ovr(y, p, c):
    t = (y == c)
    if t.sum() < args.min_test or (~t).sum() < args.min_test:
        return None
    return float(roc_auc_score(t, p[:, c]))


def metrics(idx, P, withheld):
    y, s = Y[idx], SITE[idx]
    res = {}
    site_macro = {}
    for d in np.unique(s):
        m = s == d
        a = [auc_ovr(y[m], P[m], c) for c in range(K)]
        a = [v for v in a if v is not None]
        if a:
            site_macro[SITES[d]] = float(np.mean(a))
        pred = P[m].argmax(1)
        rec = [float((pred[y[m] == c] == c).mean()) for c in range(K) if (y[m] == c).sum() >= args.min_test]
        res[f"bacc_{SITES[d]}"] = float(np.mean(rec)) if rec else None
    res["within_site_macro_auc"] = float(np.mean(list(site_macro.values()))) if site_macro else None
    res["worst_site_macro_auc"] = float(min(site_macro.values())) if site_macro else None
    res["site_macro"] = site_macro
    pooled = [auc_ovr(y, P, c) for c in range(K)]
    pooled = [v for v in pooled if v is not None]
    res["pooled_macro_auc"] = float(np.mean(pooled)) if pooled else None
    if withheld:
        w = {}
        for c, d in withheld:
            m = s == d
            v = auc_ovr(y[m], P[m], c)
            if v is not None:
                w[f"{CLASSES[c]}@{SITES[d]}"] = v
        res["withheld"] = w
        res["withheld_auc"] = float(np.mean(list(w.values()))) if w else None
    return res


def main():
    methods = args.methods.split(",")
    bridges = ([int(b) for b in args.bridges.split(",")] if args.exp == "star"
               else list(range(S)) if args.exp == "loso" else [-1])
    print(f"device {DEV}; {len(Y)} images, classes {CLASSES}, sites {SITES}")
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
                done.add((r["rep"], r["bridge"], r["method"]))
            except (ValueError, KeyError):
                pass
        print(f"{len(done)} runs already in {OUT} are skipped")
    for rep in range(args.rep0, args.rep0 + args.reps):
        for bridge in bridges:
            try:
                tr, te, tsite, withheld = design(rep, args.exp, bridge)
            except NotEstimable as e:
                print(f"rep {rep}: design skipped ({e})")
                continue
            for method in methods:
                if (rep, bridge, method) in done:
                    continue
                t0 = time.time()
                row = {"exp": args.exp, "rep": rep, "bridge": bridge, "method": method, "n_train": int(len(tr)),
                       "arch": "tiny" if args.synthetic else args.arch}
                if args.exp == "loso":
                    row["held_out_site"] = SITES[int(SITE[te][0])]
                try:
                    net = train(method, tr, seed=rep * 101 + 7)
                except NotEstimable as e:
                    row["not_estimable"] = str(e)
                    print(json.dumps(row))
                    with open(OUT, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
                    continue
                P = predict(net, te, tsite[te])
                row.update(metrics(te, P, withheld))
                row["best_epoch"] = net.best_epoch
                if args.exp == "loso" and method in ("erm", "balanced", "groupdro", "dann"):
                    r2 = metrics(te, predict(net, te, tsite[te], adabn=True), withheld)
                    row["adabn"] = {k: r2[k] for k in ("within_site_macro_auc", "pooled_macro_auc")}
                row["seconds"] = round(time.time() - t0, 1)
                print(json.dumps({k: v for k, v in row.items() if k not in ("site_macro", "withheld")}))
                with open(OUT, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
