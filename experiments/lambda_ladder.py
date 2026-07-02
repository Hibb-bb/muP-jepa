"""Phase-B pilot: lambda*-vs-d ladder for LeJEPA at proportional width.

Tests cor:ceiling of the manuscript: under proportional scaling (backbone width
n = gamma*d) with SGD, the theory predicts the optimal trade-off coefficient
lambda* is WIDTH-INVARIANT (flat in d). Utility-limited alternative: lambda*
drifts with d.

Self-contained: downloads CIFAR-10 (python version) itself, no torchvision.
Runs on cuda > mps > cpu.

Usage:
    python lambda_ladder.py                          # default ladder
    python lambda_ladder.py --dims 64 128 256 512 --lambdas 0.25 1 4 16 64 \
        --steps 3000 --seeds 2 --out results.json

Send back the printed table and the JSON.
"""
import argparse, json, os, pickle, tarfile, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- data
# The Toronto server is very slow (<100 KB/s); prefer the HuggingFace CDN
# parquet copies of the canonical dataset, fall back to the tarball.
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
HF_BASE = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text"

def _load_from_hf(root):
    import pandas as pd
    from io import BytesIO
    from PIL import Image
    splits = {}
    for split, fname in [("train", "train-00000-of-00001.parquet"),
                         ("test", "test-00000-of-00001.parquet")]:
        path = os.path.join(root, fname)
        if not os.path.isfile(path):
            print(f"downloading CIFAR-10 {split} (HF CDN) ...")
            urllib.request.urlretrieve(f"{HF_BASE}/{fname}", path)
        df = pd.read_parquet(path)
        X = np.stack([np.asarray(Image.open(BytesIO(r["bytes"])))
                      for r in df["img"]])                    # (N,32,32,3)
        splits[split] = (X.transpose(0, 3, 1, 2).astype(np.float32) / 255.0,
                         df["label"].to_numpy())
    return splits["train"] + splits["test"]

def _load_from_tarball(root):
    tgz = os.path.join(root, "cifar-10-python.tar.gz")
    folder = os.path.join(root, "cifar-10-batches-py")
    if not os.path.isdir(folder):
        if not os.path.isfile(tgz):
            print("downloading CIFAR-10 (toronto, slow) ...")
            urllib.request.urlretrieve(CIFAR_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)
    def batch(name):
        with open(os.path.join(folder, name), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"], np.array(d[b"labels"])
    Xs, Ys = [], []
    for i in range(1, 6):
        x, y = batch(f"data_batch_{i}"); Xs.append(x); Ys.append(y)
    Xtr = np.concatenate(Xs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    xte, yte = batch("test_batch")
    Xte = xte.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return Xtr, np.concatenate(Ys), Xte, yte

def load_cifar(root="cifar_data"):
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, "cifar.npz")
    if os.path.isfile(cache):
        z = np.load(cache)
        Xtr, Ytr, Xte, Yte = z["Xtr"], z["Ytr"], z["Xte"], z["Yte"]
    else:
        try:
            Xtr, Ytr, Xte, Yte = _load_from_hf(root)
        except Exception as e:
            print(f"HF route failed ({e}); falling back to tarball")
            Xtr, Ytr, Xte, Yte = _load_from_tarball(root)
        np.savez(cache, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte)
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.std(axis=(0, 2, 3), keepdims=True)
    return (Xtr - mean) / std, Ytr, (Xte - mean) / std, Yte

# ---------------------------------------------------------------- augment
def two_views(x):
    """x: (B,3,32,32) on device -> two augmented flat views (B, 3*28*28)."""
    B = x.shape[0]
    views = []
    for _ in range(2):
        # random 28x28 crop
        ij = torch.randint(0, 5, (2,), device=x.device)
        v = x[:, :, ij[0]:ij[0]+28, ij[1]:ij[1]+28].clone()
        # random horizontal flip (per batch half for speed)
        flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        v = torch.where(flip, v.flip(-1), v)
        # per-channel color jitter
        scale = 1.0 + 0.4 * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5)
        shift = 0.4 * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5)
        v = v * scale + shift
        # light gaussian noise
        v = v + 0.05 * torch.randn(v.shape, device=x.device)
        views.append(v.reshape(B, -1))
    return views

def center_view(x):
    return x[:, :, 2:30, 2:30].reshape(x.shape[0], -1)

# ---------------------------------------------------------------- model / losses
class MLP(nn.Module):
    def __init__(self, d_in, n, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d_in, n), nn.ReLU(),
            nn.Linear(n, n), nn.ReLU(),
            nn.Linear(n, d),
        )
        for m in self.f:
            if isinstance(m, nn.Linear):        # muP-style fan-in init
                nn.init.normal_(m.weight, std=m.in_features ** -0.5)
                nn.init.zeros_(m.bias)
    def forward(self, x):
        return self.f(x)

def sigreg(z, M, sigma2=1.0, rho=1.0):
    """Epps-Pulley SIGReg: mean over M random directions (fresh each call)."""
    B, d = z.shape
    a = torch.randn(d, M, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    s = z @ a                                        # (B, M)
    v = sigma2 + rho ** -2
    pair = (s.unsqueeze(0) - s.unsqueeze(1)) ** 2    # (B, B, M)
    t_rep = rho * np.sqrt(2 * np.pi) * torch.exp(-0.5 * rho**2 * pair).mean(dim=(0, 1))
    t_att = -2 * np.sqrt(2 * np.pi / v) * torch.exp(-s**2 / (2 * v)).mean(dim=0)
    return (t_rep + t_att).mean()

# ---------------------------------------------------------------- probe
def linear_probe(feats_tr, y_tr, feats_te, y_te, device, steps=500):
    ztr = F.normalize(feats_tr, dim=1); zte = F.normalize(feats_te, dim=1)
    W = nn.Linear(ztr.shape[1], 10).to(device)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(W(ztr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        acc = (W(zte).argmax(1) == y_te).float().mean().item()
    return acc

# ---------------------------------------------------------------- one config
def run_config(d, lam, seed, Xtr, Ytr, Xte, Yte, args, device):
    torch.manual_seed(seed * 7919 + d)
    n = args.gamma * d
    model = MLP(3 * 28 * 28, n, d).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    N = args.n_ssl
    Xs = torch.from_numpy(Xtr[:N]).to(device)
    for step in range(args.steps):
        idx = torch.randint(0, N, (args.batch,), device=device)
        v1, v2 = two_views(Xs[idx])
        z1, z2 = model(v1), model(v2)
        pred = ((z1 - z2) ** 2).sum(dim=1).mean() / d
        sig = 0.5 * (sigreg(z1, args.M) + sigreg(z2, args.M))
        loss = pred + lam * sig
        opt.zero_grad(); loss.backward(); opt.step()
    # features + diagnostics
    with torch.no_grad():
        f_tr = model(center_view(torch.from_numpy(Xtr[:args.n_probe]).to(device)))
        f_te = model(center_view(torch.from_numpy(Xte).to(device)))
        Z = f_tr - f_tr.mean(0, keepdim=True)
        S = (Z.T @ Z) / Z.shape[0]
        tr, frob = torch.diagonal(S).sum().item(), S.norm().item()
        r_eff = tr ** 2 / frob ** 2
    y_tr = torch.from_numpy(Ytr[:args.n_probe]).long().to(device)
    y_te = torch.from_numpy(Yte).long().to(device)
    acc = linear_probe(f_tr, y_tr, f_te, y_te, device)
    return dict(d=d, lam=lam, seed=seed, acc=acc, r_eff=r_eff,
                trace=tr, pred=pred.item(), sig=sig.item())

# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dims", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 1.0, 4.0, 16.0, 64.0])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--gamma", type=int, default=4, help="backbone width n = gamma*d")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--n_ssl", type=int, default=20000)
    p.add_argument("--n_probe", type=int, default=10000)
    p.add_argument("--out", type=str, default="lambda_ladder_results.json")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    Xtr, Ytr, Xte, Yte = load_cifar()

    results = []
    if os.path.isfile(args.out):                      # resume
        results = json.load(open(args.out))
    done = {(r["d"], r["lam"], r["seed"]) for r in results}

    for seed in range(args.seeds):
        for d in args.dims:
            for lam in args.lambdas:
                if (d, lam, seed) in done:
                    continue
                t0 = time.time()
                r = run_config(d, lam, seed, Xtr, Ytr, Xte, Yte, args, device)
                r["minutes"] = (time.time() - t0) / 60
                results.append(r)
                json.dump(results, open(args.out, "w"), indent=1)
                print(f"d={d:4d} lam={lam:7.2f} seed={seed} | acc={r['acc']:.4f} "
                      f"r_eff={r['r_eff']:6.1f}/{d} trace={r['trace']:8.1f} "
                      f"({r['minutes']:.1f} min)")

    # ---- summary table: lambda* per d ----
    print("\n===== lambda* per d (mean acc over seeds) =====")
    print(f"{'d':>6} | " + " ".join(f"{l:>8.2f}" for l in args.lambdas) + " |  lambda*")
    for d in args.dims:
        accs = []
        for lam in args.lambdas:
            xs = [r["acc"] for r in results if r["d"] == d and r["lam"] == lam]
            accs.append(np.mean(xs) if xs else float("nan"))
        best = args.lambdas[int(np.nanargmax(accs))]
        print(f"{d:>6} | " + " ".join(f"{a:8.4f}" for a in accs) + f" | {best:8.2f}")
    print("\nTheory (cor:ceiling): flat lambda* across d at proportional width.")

if __name__ == "__main__":
    main()
