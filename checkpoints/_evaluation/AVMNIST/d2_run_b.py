"""[rev-B] Copy of d2_run.py with three pre-specified IMF variants borrowed from the baselines (RUN_LOG 2026-12-08, analysis B).
  imf_b1  cross-modal gate (CA-style): S_i <- S_i * sigmoid(G_i([r_j for j != i], s_i)) before the sum (convolution);
          G_i = Linear((N-1) H + H, H); s_i = the modality's clamped auxiliary scale, so the variance can lower the modality's weight.
  imf_b2  per-modality heads (ARL/AUG/GM/late-style): Linear(H, C) on each S_i; every IMF loss (all three bilevel steps)
          = fused loss + sum_i unimodal loss (weight 1, as ARL); prediction from the fused head only.
  imf_b3  b1 + b2.
With --model imf (or poe/concat/gate/late/uni) this file behaves exactly as d2_run.py (checked by re-running d2_es seed 0).
Original docstring follows.
[rev-D2] Runner for the real-data benchmarks of D2 (datasets/D2/<DS>/d2.npz, built by datasets/D2/prepare_d2.py).

Copy of proposed/D1/d1_run.py (models, bilevel training, metrics and outputs unchanged; see that docstring), with:
  data      d2.npz: X0..X{N-1} (n, d_i) float32 fixed-length modality features, y (n,), train/val/test index arrays
            (the dataset's standard split). Features are z-scored with TRAIN statistics here.
  models    imf, poe, concat, gate as in D1, plus
            late   per-modality encoder -> BatchNorm -> Linear(H,H) -> ReLU -> Linear(H,C), logits averaged over modalities
            uni<k> unimodal classifier on modality k (same head as late), for the modality-dominance context
  no oracle (real data).
  multilabel (y of shape (n, C), e.g. MM-IMDb genres): sigmoid outputs, BCE-with-logits loss (mean over labels) in place of
            cross-entropy for every model and every IMF step, threshold 0.5; the IMF auxiliary/main split is not stratified.
            Metrics: mf1 = macro-F1, wf1 = weighted F1, micro_f1, samples_f1, acc = exact-match (subset) accuracy, nll = mean
            per-label binary NLL, ece = binary ECE over all (instance, label) probabilities (15 bins).
--select best_val (added 2026-11-29, after the first final-epoch D2 runs): early stopping on val M-F1 for every model.
All models share the encoder relu(W_i x_i) of width H; (lr, H) are selected on the val split only.
"""
import argparse, copy, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import cross_entropy as _ce, binary_cross_entropy_with_logits as _bce
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # [share] rev_io.py and optimizer.py (copy of proposed/MuSTARD/optimizer.py) sit next to this file
import rev_io  # noqa: E402
from optimizer import MetaSGD  # noqa: E402  (the historical MetaSGD)

D2DIR = os.environ.get("D2_DATA", os.path.join(HERE, "..", "data"))  # [share] built d2.npz files: <D2DIR>/<DS>/d2.npz

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--model", required=True, choices=["imf", "poe", "concat", "gate", "late", "imf_b1", "imf_b2", "imf_b3"] + [f"uni{k}" for k in range(8)])
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--H", type=int, default=64)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--T", type=int, default=5)
ap.add_argument("--blr", type=float, default=1.0, help="aux lr = blr * lr (MuSTARD IMF_tuned: 1)")
ap.add_argument("--ratio", type=float, default=0.3)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval", choices=["val", "test"], default="test")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--select", choices=["final", "best_val"], default="final",
                help="final: final-epoch model (default, as the first D2 runs); best_val: early stopping = the epoch with the highest "
                     "val M-F1 (single pass, ties -> earlier epoch), weights restored before testing; same rule for every model")
args = ap.parse_args()
torch.set_num_threads(args.threads)
np.random.seed(args.seed); torch.manual_seed(args.seed)
import random; random.seed(args.seed)

z = np.load(os.path.join(D2DIR, args.ds, "d2.npz"))
N = sum(1 for k in z.files if re.fullmatch(r"X\d+", k))
X = [np.asarray(z[f"X{i}"], np.float32) for i in range(N)]
y = np.asarray(z["y"], np.int64); ML = y.ndim == 2; C = int(y.shape[1]) if ML else int(y.max() + 1)
cross_entropy = (lambda lo, t: _bce(lo, t.float())) if ML else _ce
tr, va, te = z["train"], z["val"], z["test"]
assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
for i in range(N):                               # z-score with train statistics only
    m, sd = X[i][tr].mean(0), X[i][tr].std(0) + 1e-6
    X[i] = np.nan_to_num((X[i] - m) / sd).astype(np.float32)
if args.model.startswith("uni"):
    X, N = [X[int(args.model[3:])]], 1
dims = [x.shape[1] for x in X]
H = args.H
softplus = nn.Softplus(beta=1)


def clampp(mu, s):
    return torch.clamp(mu, -2, 2), torch.clamp(s, 0, 2)


def combine(mean, var, inp):
    mean, var = clampp(mean, var)
    return inp + softplus(mean + var * torch.randn_like(mean))


class Aux(nn.Module):            # Meta_net: per-modality (mu, s) = relu(Linear(x))
    def __init__(self):
        super().__init__()
        self.mu = nn.ModuleList([nn.Linear(k, H) for k in dims]); self.s = nn.ModuleList([nn.Linear(k, H) for k in dims])
    def forward(self, xs):
        return [(torch.relu(m(x)), torch.relu(s(x))) for m, s, x in zip(self.mu, self.s, xs)]


class AuxCat(nn.Module):         # Meta_net_cat
    def __init__(self, p=0.1):
        super().__init__(); self.fc = nn.Linear(H, H); self.fc_2 = nn.Linear(H, H); self.dropout = nn.Dropout(p)
    def forward(self, x):
        return torch.relu(self.dropout(self.fc(x))), torch.relu(self.dropout(self.fc_2(x)))


class IMFNet(nn.Module):
    def __init__(self, poe=False, gate=False, heads=False):
        super().__init__()
        self.poe = poe; self.use_gate = gate; self.use_heads = heads; self.uni = []
        self.enc = nn.ModuleList([nn.Linear(k, H, bias=False) for k in dims])
        self.cat_norm = nn.BatchNorm1d(H)
        self.mu = nn.Linear(H, H); self.sigma = nn.Linear(H, H)
        self.early = nn.Linear(H, C)
        if gate:   # [rev-B1]
            self.G = nn.ModuleList([nn.Linear((N - 1) * H + H, H) for _ in dims])
        if heads:  # [rev-B2]
            self.heads = nn.ModuleList([nn.Linear(H, C) for _ in dims])

    def modality(self, xs, aux):
        r = [torch.relu(e(x)) for e, x in zip(self.enc, xs)]
        return r, [clampp(m, s) for m, s in aux(xs)]

    def forward(self, xs, aux, auxcat):
        r, pri = self.modality(xs, aux)
        if self.poe:
            prec = [1.0 / (s * s + 1e-4) for _, s in pri]
            P = sum(prec)
            mP = sum((ri + mu) * p for ri, (mu, _), p in zip(r, pri, prec)) / P
            fused = softplus(mP + P.rsqrt() * torch.randn_like(mP))
        elif not (self.use_gate or self.use_heads):
            fused = sum(ri + softplus(mu + s * torch.randn_like(mu)) for ri, (mu, s) in zip(r, pri))
        else:      # [rev-B] same per-modality evidence sample S_i as IMF, then optional gate, then the sum
            S = [ri + softplus(mu + s * torch.randn_like(mu)) for ri, (mu, s) in zip(r, pri)]
            if self.use_gate:
                S = [Si * torch.sigmoid(self.G[i](torch.cat([r[j] for j in range(N) if j != i] + [pri[i][1]], 1)))
                     for i, Si in enumerate(S)]
            self.uni = [h(Si) for h, Si in zip(self.heads, S)] if self.use_heads else []
            fused = sum(S)
        fused = self.cat_norm(fused)
        mc, vc = auxcat(fused)
        fused = combine(mc, vc, fused)
        fused = combine(torch.relu(self.mu(fused)), torch.relu(self.sigma(fused)), 0)
        return self.early(fused)


class Concat(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(k, H, bias=False) for k in dims])
        self.norm = nn.BatchNorm1d(N * H); self.l1 = nn.Linear(N * H, H); self.out = nn.Linear(H, C)
    def forward(self, xs, *a):
        h = torch.cat([torch.relu(e(x)) for e, x in zip(self.enc, xs)], 1)
        return self.out(torch.relu(self.l1(self.norm(h))))


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(k, H, bias=False) for k in dims])
        self.U = nn.Linear(N * H, H); self.v = nn.Linear(H, N)
        self.norm = nn.BatchNorm1d(H); self.l1 = nn.Linear(H, H); self.out = nn.Linear(H, C)
    def forward(self, xs, *a):
        hs = [torch.relu(e(x)) for e, x in zip(self.enc, xs)]
        alpha = torch.softmax(self.v(torch.tanh(self.U(torch.cat(hs, 1)))), 1)          # (B, N)
        fused = sum(alpha[:, i:i + 1] * h for i, h in enumerate(hs))
        return self.out(torch.relu(self.l1(self.norm(fused))))


class Late(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(k, H, bias=False) for k in dims])
        self.norm = nn.ModuleList([nn.BatchNorm1d(H) for _ in dims]); self.l1 = nn.ModuleList([nn.Linear(H, H) for _ in dims])
        self.out = nn.ModuleList([nn.Linear(H, C) for _ in dims])
    def forward(self, xs, *a):
        return sum(o(torch.relu(l(n(torch.relu(e(x)))))) for e, n, l, o, x in zip(self.enc, self.norm, self.l1, self.out, xs)) / len(xs)


tensor = lambda idx: [torch.from_numpy(x[idx]) for x in X]
Xtr, ytr = tensor(tr), torch.from_numpy(y[tr])
stoch = args.model in ("imf", "poe", "imf_b1", "imf_b2", "imf_b3")
VAR = dict(gate=args.model in ("imf_b1", "imf_b3"), heads=args.model in ("imf_b2", "imf_b3"))  # [rev-B]


def L(net, xs, yy):  # [rev-B] fused loss (+ unimodal losses for b2/b3); identical to cross_entropy(net(...)) for imf/poe
    out = cross_entropy(net(xs, aux, auxcat), yy)
    return out + sum(cross_entropy(u, yy) for u in net.uni) if net.use_heads else out
if stoch:
    model = IMFNet(poe=args.model == "poe", **VAR); aux = Aux(); auxcat = AuxCat()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-3)
    opt_a = torch.optim.SGD(list(aux.parameters()) + list(auxcat.parameters()), lr=args.lr * args.blr, momentum=0.9, weight_decay=1e-3)
else:
    model = {"concat": Concat, "gate": Gate}.get(args.model, Late)(); aux = auxcat = None
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-3)
n_params = sum(p.numel() for m in [model, aux, auxcat] if m is not None for p in m.parameters())


def batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]   # drop_last, as the historical loaders


@torch.no_grad()
def predict(idx, n_pass):
    model.eval()
    if aux is not None:
        aux.eval(); auxcat.eval()
    xs = tensor(idx)
    ps = [(torch.sigmoid if ML else lambda t: torch.softmax(t, 1))(model(xs, aux, auxcat)) for _ in range(n_pass)]
    return ps[0].numpy(), torch.stack(ps).mean(0).numpy()


def ece(p, yy, bins=15):
    conf, pred = p.max(1), p.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == yy[m]).mean() - conf[m].mean())
    return float(e)


def summ(p, yy):
    if ML:
        pr = (p >= 0.5).astype(int); q = np.clip(p.astype(np.float64), 1e-12, 1 - 1e-12)   # float64 (float32 1-1e-12 rounds to 1)
        pb = np.stack([1 - p.ravel(), p.ravel()], 1)
        return {"mf1": 100 * f1_score(yy, pr, average="macro", zero_division=0), "wf1": 100 * f1_score(yy, pr, average="weighted", zero_division=0),
                "micro_f1": 100 * f1_score(yy, pr, average="micro", zero_division=0),
                "samples_f1": 100 * f1_score(yy, pr, average="samples", zero_division=0), "acc": 100 * accuracy_score(yy, pr),
                "nll": float(-(yy * np.log(q) + (1 - yy) * np.log(1 - q)).mean()), "ece": 100 * ece(pb, yy.ravel())}
    r = rev_io.metrics(yy, p.argmax(1))
    r["nll"] = float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean()); r["ece"] = 100 * ece(p, yy)
    return r



rng = np.random.default_rng(args.seed)
t0 = time.time(); ep_times = []; val_curve = []; best = (-1.0, -1, None)
for ep in range(args.epochs):
    te0 = time.time()
    if not stoch:
        model.train()
        for b in batches(len(ytr), args.bs, rng):
            loss = cross_entropy(model([x[b] for x in Xtr]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
    else:
        mi, ai = train_test_split(np.arange(len(ytr)), test_size=args.ratio, stratify=None if ML else ytr.numpy(),
                                  random_state=int(rng.integers(1 << 31)))
        mb, ab = batches(len(mi), args.bs, rng), batches(len(ai), math.floor(args.bs * args.ratio), rng)
        for k, b in enumerate(mb):
            b = mi[b]; a = ai[ab[k % len(ab)]]
            xb, yb = [x[b] for x in Xtr], ytr[b]; xa, ya = [x[a] for x in Xtr], ytr[a]
            # (i) provisional main step
            model_hat = IMFNet(poe=model.poe, **VAR); model_hat.load_state_dict(model.state_dict()); model_hat.train()
            aux.eval(); auxcat.eval()
            l_hat = sum(L(model_hat, xb, yb) for _ in range(args.T)) / args.T
            g = torch.autograd.grad(l_hat, model_hat.parameters(), create_graph=True)
            oh = MetaSGD(model_hat, model_hat.parameters(), lr=args.lr); oh.load_state_dict(opt.state_dict()); oh.meta_step(g)
            # (ii) aux update from the post-adaptation loss on the aux split
            model.eval(); aux.train(); auxcat.train()
            l_a = sum(L(model_hat, xa, ya) for _ in range(args.T)) / args.T
            opt_a.zero_grad(); l_a.backward(inputs=list(aux.parameters()) + list(auxcat.parameters())); opt_a.step()
            # (iii) main update with the improved prior
            model.train(); aux.eval(); auxcat.eval()
            l = sum(L(model, xb, yb) for _ in range(args.T)) / args.T
            opt.zero_grad(); l.backward(); opt.step()
    ep_times.append(time.time() - te0)
    if args.select == "best_val":
        vm = summ(predict(va, 1)[0], y[va])["mf1"]; val_curve.append(vm)
        if vm > best[0]:
            best = (vm, ep, copy.deepcopy([m.state_dict() for m in (model, aux, auxcat) if m is not None]))
train_sec = time.time() - t0
if args.select == "best_val":
    for m, sd in zip([m for m in (model, aux, auxcat) if m is not None], best[2]):
        m.load_state_dict(sd)


npass = args.T if stoch else 1
os.makedirs(args.out_dir, exist_ok=True)
res = {"selection": ("early stopping: best val M-F1 epoch %d of %d" % (best[1] + 1, args.epochs)) if args.select == "best_val"
       else "none: fixed epoch budget, final-epoch model", "best_epoch": int(best[1] + 1) if args.select == "best_val" else None,
       "val_curve_mf1": val_curve or None, "eval": args.eval, "n_params": int(n_params),
       "train_sec": round(train_sec, 2), "sec_per_epoch": float(np.mean(ep_times)), "N": int(N)}
for split, idx in [("val", va)] + ([("test", te)] if args.eval == "test" else []):
    p1, pm = predict(idx, npass)
    res[split] = summ(p1, y[idx])
    if stoch:
        res[split + "_mc"] = summ(pm, y[idx])
    if split == "test":
        np.save(os.path.join(args.out_dir, "test_probs.npy"), p1.astype(np.float32))
        np.save(os.path.join(args.out_dir, "test_labels.npy"), y[idx])
        if stoch:
            np.save(os.path.join(args.out_dir, "test_probs_mc.npy"), pm.astype(np.float32))
# latency of one test-time forward pass (batch 1 and 64), on validation inputs, with the configured CPU threads
model.eval()
with torch.no_grad():
    for nm, xs in [("latency_ms_b1", tensor(va[:1])), ("latency_ms_b64", tensor(va[:64]))]:
        for _ in range(3):
            model(xs, aux, auxcat)
        t1 = time.perf_counter()
        for _ in range(20):
            model(xs, aux, auxcat)
        res[nm] = 1000 * (time.perf_counter() - t1) / 20
if stoch and args.eval == "test":
    with torch.no_grad():
        xs = tensor(te)
        r, pri = model.modality(xs, aux)
        v = np.stack([torch.stack([softplus(mu + s * torch.randn_like(mu)) for _ in range(32)]).var(0).numpy()
                      for mu, s in pri], 1)                                   # (n, N, H)
    np.save(os.path.join(args.out_dir, "test_var.npy"), v.astype(np.float32))
json.dump(res, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2)
rev_io.write_config(args.out_dir, args, {"N": int(N), "C": C, "multilabel": bool(ML), "dims": dims, "n_train": int(len(tr))},
                    [os.path.abspath(__file__), os.path.join(D2DIR, "prepare_d2.py")])
print("[rev-B]", json.dumps({k: res[k] for k in res if k in ("val", "test", "train_sec")}))
