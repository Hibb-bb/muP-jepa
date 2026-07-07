"""Phase-B: lambda*-vs-d ladder for LeJEPA under a faithful muP parametrization.

Tests cor:ceiling of the manuscript. Two regimes:
  - proportional width (default, n = gamma*d): theory predicts lambda* FLAT in d
  - fixed backbone (--fixed-n N): theory predicts lambda* ~ sqrt(d)

muP here follows the spectral condition (Yang-Simon-Bernstein) for SGD:
  - init:  W_l ~ N(0, s^2),  s = sqrt(n_out/n_in) / (sqrt(n_in) + sqrt(n_out)),
           so ||W_l||_* = Theta(sqrt(n_out/n_in)) with constant ~1
  - per-layer lr:  eta_l = base_lr * (n_out/n_in)
  (--parametrization standard falls back to fan-in init + global lr.)

Encoder: depth-L ReLU MLP (bias-free, matching the theory), widths
d_in -> n -> ... -> n -> d.

Datasets: cifar10 | cifar100 (torchvision if available, else HF parquet CDN).

Example arms (results append to one JSON; resume keys include all config):
    python lambda_ladder.py --dataset cifar100 --seeds 5
    python lambda_ladder.py --dataset cifar100 --fixed-n 1024 --dims 32 64 128 256
    for B in 64 128 256 512 1024; do python lambda_ladder.py --dims 128 --batch $B; done
    python lambda_ladder.py --parametrization standard        # comparison arm

Send back the printed table and the JSON.
"""
import argparse, json, os, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- data
HF_URLS = {
    "cifar10": ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text",
                {"train": "train-00000-of-00001.parquet",
                 "test": "test-00000-of-00001.parquet"}, "img", "label"),
    "cifar100": ("https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100",
                 {"train": "train-00000-of-00001.parquet",
                  "test": "test-00000-of-00001.parquet"}, "img", "fine_label"),
}

def _load_torchvision(root, dataset):
    from torchvision.datasets import CIFAR10, CIFAR100
    cls = CIFAR10 if dataset == "cifar10" else CIFAR100
    train = cls(root=root, train=True, download=True)
    test = cls(root=root, train=False, download=True)
    Xtr = train.data.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    Xte = test.data.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return Xtr, np.asarray(train.targets), Xte, np.asarray(test.targets)

def _load_hf(root, dataset):
    import pandas as pd
    from io import BytesIO
    from PIL import Image
    base, files, imgcol, labcol = HF_URLS[dataset]
    out = {}
    for split, fname in files.items():
        path = os.path.join(root, f"{dataset}-{fname}")
        if not os.path.isfile(path):
            print(f"downloading {dataset} {split} (HF CDN) ...")
            urllib.request.urlretrieve(f"{base}/{fname}", path)
        df = pd.read_parquet(path)
        X = np.stack([np.asarray(Image.open(BytesIO(r["bytes"]))) for r in df[imgcol]])
        out[split] = (X.transpose(0, 3, 1, 2).astype(np.float32) / 255.0,
                      df[labcol].to_numpy())
    return out["train"] + out["test"]

def load_data(root, dataset):
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, f"{dataset}.npz")
    if os.path.isfile(cache):
        z = np.load(cache)
        Xtr, Ytr, Xte, Yte = z["Xtr"], z["Ytr"], z["Xte"], z["Yte"]
    else:
        try:
            Xtr, Ytr, Xte, Yte = _load_torchvision(root, dataset)
        except Exception as e:
            print(f"torchvision route failed ({e}); using HF parquet")
            Xtr, Ytr, Xte, Yte = _load_hf(root, dataset)
        np.savez_compressed(cache, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte)
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.std(axis=(0, 2, 3), keepdims=True).clip(min=1e-6)
    return ((Xtr - mean) / std).astype(np.float32), Ytr.astype(np.int64), \
           ((Xte - mean) / std).astype(np.float32), Yte.astype(np.int64)

# ---------------------------------------------------------------- augment
def two_views(x):
    """x: (B,3,32,32) on device -> two augmented flat views (B, 3*28*28)."""
    B = x.shape[0]
    views = []
    for _ in range(2):
        ij = torch.randint(0, 5, (2,), device=x.device)
        v = x[:, :, ij[0]:ij[0]+28, ij[1]:ij[1]+28].clone()
        flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        v = torch.where(flip, v.flip(-1), v)
        scale = 1.0 + 0.4 * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5)
        shift = 0.4 * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5)
        v = v * scale + shift
        v = v + 0.05 * torch.randn(v.shape, device=x.device)
        views.append(v.reshape(B, -1))
    return views

def center_view(x):
    return x[:, :, 2:30, 2:30].reshape(x.shape[0], -1)

# ---------------------------------------------------------------- model
class MLP(nn.Module):
    """Depth-L bias-free ReLU MLP: d_in -> n -> ... -> n -> d."""
    def __init__(self, d_in, n, d, depth, param, optimizer="sgd"):
        super().__init__()
        widths = [d_in] + [n] * (depth - 1) + [d]
        layers = []
        for k in range(depth):
            layers.append(nn.Linear(widths[k], widths[k + 1], bias=False))
            if k < depth - 1:
                layers.append(nn.ReLU())
        self.f = nn.Sequential(*layers)
        self.lr_mults = []
        for m in self.f:
            if isinstance(m, nn.Linear):
                n_in, n_out = m.in_features, m.out_features
                if param == "mup":       # spectral init: ||W||_* ~ sqrt(n_out/n_in)
                    s = np.sqrt(n_out / n_in) / (np.sqrt(n_in) + np.sqrt(n_out))
                    if optimizer == "adamw":   # muP-Adam: eta_l ~ 1/fan_in
                        self.lr_mults.append(256.0 / n_in)   # normalized so base_lr
                    else:                                    # is the lr of a 256-fan-in layer
                        self.lr_mults.append(n_out / n_in)   # SGD: eta_l ~ n_out/n_in
                else:                    # standard: fan-in init, global lr
                    s = n_in ** -0.5
                    self.lr_mults.append(1.0)
                nn.init.normal_(m.weight, std=s)

    def forward(self, x):
        return self.f(x)

    def last_linear(self):
        return [m for m in self.f if isinstance(m, nn.Linear)][-1]

    def param_groups(self, base_lr):
        linears = [m for m in self.f if isinstance(m, nn.Linear)]
        return [{"params": m.parameters(), "lr": base_lr * mult}
                for m, mult in zip(linears, self.lr_mults)]


class ViT(nn.Module):
    """Pre-LN ViT-lite on the 28x28 crops: 4x4 patches -> 49 tokens, `depth`
    blocks of width n, mean-pool -> d embedding.

    muP arm mirrors mup/examples/Transformer where the transformer part
    matters: head count FIXED (nhead=4) so d_head = n/4 grows with width,
    attention scaling 1/d_head instead of 1/sqrt(d_head) (their modification
    3), zero-init query weights (their modification 4); plus our Table-1
    treatment of the linear stacks: spectral init and per-layer lr multipliers
    (SGD: n_out/n_in, AdamW: 256/n_in). Vector-like params (LayerNorm, pos
    emb) train at base lr. Standard arm: fan-in init, 1/sqrt(d_head), global
    lr, normal-init queries."""
    def __init__(self, n, d, depth, param, optimizer="adamw", nhead=4):
        super().__init__()
        self.n, self.nhead, self.param = n, nhead, param
        assert n % nhead == 0
        P = 4
        self.ntok = (28 // P) ** 2
        self.patch = nn.Linear(3 * P * P, n, bias=False)
        self.pos = nn.Parameter(0.02 * torch.randn(self.ntok, n))
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(n),
                q=nn.Linear(n, n, bias=False), k=nn.Linear(n, n, bias=False),
                v=nn.Linear(n, n, bias=False), o=nn.Linear(n, n, bias=False),
                ln2=nn.LayerNorm(n),
                up=nn.Linear(n, 4 * n, bias=False),
                down=nn.Linear(4 * n, n, bias=False))))
        self.ln_f = nn.LayerNorm(n)
        self.head = nn.Linear(n, d, bias=False)
        self._mults = []
        mats = [self.patch] + [blk[k] for blk in self.blocks
                               for k in ("q", "k", "v", "o", "up", "down")] + [self.head]
        for m in mats:
            n_in, n_out = m.in_features, m.out_features
            if param == "mup":
                s = np.sqrt(n_out / n_in) / (np.sqrt(n_in) + np.sqrt(n_out))
                mult = 256.0 / n_in if optimizer == "adamw" else n_out / n_in
            else:
                s = n_in ** -0.5
                mult = 1.0
            nn.init.normal_(m.weight, std=s)
            self._mults.append((m, mult))
        if param == "mup":
            for blk in self.blocks:
                nn.init.zeros_(blk["q"].weight)

    def last_linear(self):
        return self.head

    def param_groups(self, base_lr):
        groups = [{"params": m.parameters(), "lr": base_lr * mult}
                  for m, mult in self._mults]
        vec = [self.pos]
        for blk in self.blocks:
            vec += list(blk["ln1"].parameters()) + list(blk["ln2"].parameters())
        vec += list(self.ln_f.parameters())
        groups.append({"params": vec, "lr": base_lr})
        return groups

    def forward(self, x):
        B = x.shape[0]
        img = x.view(B, 3, 28, 28)
        p = img.unfold(2, 4, 4).unfold(3, 4, 4)          # B,3,7,7,4,4
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(B, self.ntok, 48)
        h = self.patch(p) + self.pos
        dh = self.n // self.nhead
        scale = (1.0 / dh) if self.param == "mup" else dh ** -0.5
        for blk in self.blocks:
            z = blk["ln1"](h)
            q = blk["q"](z).view(B, self.ntok, self.nhead, dh).transpose(1, 2)
            k = blk["k"](z).view(B, self.ntok, self.nhead, dh).transpose(1, 2)
            v = blk["v"](z).view(B, self.ntok, self.nhead, dh).transpose(1, 2)
            att = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
            u = (att @ v).transpose(1, 2).reshape(B, self.ntok, self.n)
            h = h + blk["o"](u)
            h = h + blk["down"](F.gelu(blk["up"](blk["ln2"](h))))
        return self.head(self.ln_f(h).mean(dim=1))

# ---------------------------------------------------------------- losses
def sigreg(z, M, sigma2=1.0, rho=1.0):
    """Epps-Pulley SIGReg: mean over M random directions (fresh each call)."""
    B, d = z.shape
    a = torch.randn(d, M, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    s = z @ a
    v = sigma2 + rho ** -2
    pair = (s.unsqueeze(0) - s.unsqueeze(1)) ** 2
    t_rep = rho * np.sqrt(2 * np.pi) * torch.exp(-0.5 * rho**2 * pair).mean(dim=(0, 1))
    t_att = -2 * np.sqrt(2 * np.pi / v) * torch.exp(-s**2 / (2 * v)).mean(dim=0)
    return (t_rep + t_att).mean()

# ---------------------------------------------------------------- probe
def eval_probe(feats_tr, y_tr, feats_te, y_te, device, num_classes,
               kind="linear", steps=500):
    """kind='linear': single layer (primary metric; matches the linear-readout
    theory). kind='mlp': one hidden layer of width max(512, d) (robustness
    check; a stronger probe can partially unfold anisotropy on its own)."""
    ztr = F.normalize(feats_tr, dim=1); zte = F.normalize(feats_te, dim=1)
    dim = ztr.shape[1]
    if kind == "mlp":
        W = nn.Sequential(nn.Linear(dim, max(512, dim)), nn.ReLU(),
                          nn.Linear(max(512, dim), num_classes)).to(device)
        steps = max(steps, 800)
    else:
        W = nn.Linear(dim, num_classes).to(device)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(W(ztr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        acc = (W(zte).argmax(1) == y_te).float().mean().item()
    return acc

# ---------------------------------------------------------------- one config
def run_config(d, lam, seed, n, Xtr, Ytr, Xte, Yte, args, device, num_classes):
    torch.manual_seed(seed * 7919 + d * 13 + n)
    if args.arch == "vit":
        model = ViT(n, d, args.depth, args.parametrization,
                    args.optimizer).to(device)
    else:
        model = MLP(3 * 28 * 28, n, d, args.depth, args.parametrization,
                    args.optimizer).to(device)
    N = args.n_ssl
    Xs = torch.from_numpy(Xtr[:N]).to(device)
    if args.calibrate_scale:
        # trace-match the embedding at init: one forward batch, rescale the
        # output layer by a scalar so tr(Sigma-hat) = d * sigma^2. Removes the
        # low-ceiling warmup phase (rem:warmupLR); muP lr scalings untouched.
        with torch.no_grad():
            z0 = model(center_view(Xs[:512]))
            z0 = z0 - z0.mean(0, keepdim=True)
            tr0 = (z0 ** 2).mean(0).sum().item()
            model.last_linear().weight.mul_(np.sqrt(d / max(tr0, 1e-30)))
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.param_groups(args.lr), weight_decay=0.0)
    else:
        opt = torch.optim.SGD(model.param_groups(args.lr), momentum=0.9)
    pred = sig = torch.tensor(float("nan"))
    traj = []
    Xev = torch.from_numpy(Xtr[:2048]).to(device) if args.log_every > 0 else None
    def snapshot(step):
        with torch.no_grad():
            z = model(center_view(Xev))
            Zc = z - z.mean(0, keepdim=True)
            S = (Zc.T @ Zc) / Zc.shape[0]
            t_, f_ = torch.diagonal(S).sum().item(), S.norm().item()
            re = t_ ** 2 / f_ ** 2 if np.isfinite(f_) and f_ > 0 else float("nan")
            traj.append([step, float(t_), float(re)])
    for step in range(args.steps):
        if args.log_every > 0 and step % args.log_every == 0:
            snapshot(step)
        idx = torch.randint(0, N, (args.batch,), device=device)
        v1, v2 = two_views(Xs[idx])
        z1, z2 = model(v1), model(v2)
        pred = ((z1 - z2) ** 2).sum(dim=1).mean() / d
        sig = 0.5 * (sigreg(z1, args.M) + sigreg(z2, args.M))
        loss = pred + lam * sig
        opt.zero_grad(); loss.backward(); opt.step()
    if args.log_every > 0:
        snapshot(args.steps)
    # end-of-training SSL loss, averaged over eval batches (stable, for
    # loss-vs-lr plots a la TP5; 'pred'/'sig' keep the last train-batch values)
    with torch.no_grad():
        ep, es = [], []
        for _ in range(20):
            idx = torch.randint(0, N, (args.batch,), device=device)
            v1, v2 = two_views(Xs[idx])
            z1, z2 = model(v1), model(v2)
            ep.append((((z1 - z2) ** 2).sum(dim=1).mean() / d).item())
            es.append((0.5 * (sigreg(z1, args.M) + sigreg(z2, args.M))).item())
        eval_pred, eval_sig = float(np.mean(ep)), float(np.mean(es))
        eval_loss = eval_pred + lam * eval_sig
    with torch.no_grad():
        f_tr = model(center_view(torch.from_numpy(Xtr[:args.n_probe]).to(device)))
        f_te = model(center_view(torch.from_numpy(Xte).to(device)))
        Z = f_tr - f_tr.mean(0, keepdim=True)
        S = (Z.T @ Z) / Z.shape[0]
        tr, frob = torch.diagonal(S).sum().item(), S.norm().item()
        if not (np.isfinite(tr) and np.isfinite(frob)):
            tr, frob, r_eff, collapsed = float("nan"), float("nan"), float("nan"), True
        elif frob == 0.0:
            r_eff, collapsed = 0.0, True
        else:
            r_eff, collapsed = tr ** 2 / frob ** 2, False
    y_tr = torch.from_numpy(Ytr[:args.n_probe]).long().to(device)
    y_te = torch.from_numpy(Yte).long().to(device)
    acc_lin = eval_probe(f_tr, y_tr, f_te, y_te, device, num_classes, "linear")
    acc_mlp = eval_probe(f_tr, y_tr, f_te, y_te, device, num_classes, "mlp")
    acc = acc_mlp if args.probe == "mlp" else acc_lin
    return dict(d=d, lam=lam, seed=seed, n=n, batch=args.batch,
                dataset=args.dataset, depth=args.depth, arch=args.arch,
                param=args.parametrization, calib=args.calibrate_scale,
                opt=args.optimizer, probe=args.probe, tag=args.tag,
                lr=args.lr, steps=args.steps,
                acc=acc, acc_lin=acc_lin, acc_mlp=acc_mlp,
                r_eff=r_eff, trace=tr, pred=pred.item(),
                sig=sig.item(), eval_pred=eval_pred, eval_sig=eval_sig,
                eval_loss=eval_loss, collapsed=collapsed,
                traj=traj if traj else None)

# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dims", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 1.0, 4.0, 16.0, 64.0])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--gamma", type=int, default=4, help="backbone width n = gamma*d")
    p.add_argument("--fixed-n", type=int, default=None,
                   help="fixed backbone width (overrides gamma; theory: lambda* ~ sqrt(d))")
    p.add_argument("--widths", type=int, nargs="+", default=None,
                   help="TP5 mode: sweep these backbone widths n at fixed d "
                        "(use with a single --dims value; the embedding plays "
                        "the role of the fixed-dim readout)")
    p.add_argument("--depth", type=int, default=4,
                   help="MLP: number of Linear layers; ViT: number of blocks")
    p.add_argument("--arch", choices=["mlp", "vit"], default="mlp",
                   help="vit: pre-LN ViT-lite (4x4 patches, nhead=4 fixed so "
                        "d_head grows with n; muP arm uses 1/d_head attention "
                        "and zero-init queries a la mup/examples/Transformer)")
    p.add_argument("--parametrization", choices=["mup", "standard"], default="mup")
    p.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd",
                   help="adamw uses muP-Adam per-layer lr (~1/fan_in, normalized "
                        "to fan_in=256); try base lr ~1e-3..1e-2")
    p.add_argument("--calibrate-scale", action="store_true",
                   help="rescale output layer at init so tr(Sigma) = d*sigma^2 "
                        "(removes the init-scale warmup phase under muP init)")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--n_ssl", type=int, default=20000)
    p.add_argument("--n_probe", type=int, default=10000)
    p.add_argument("--probe", choices=["linear", "mlp"], default="mlp",
                   help="which probe fills the 'acc' field; both acc_lin and "
                        "acc_mlp are always recorded")
    p.add_argument("--log-every", type=int, default=0,
                   help="if >0, record (step, trace, r_eff) every K steps on a "
                        "fixed 2048-sample slice (for isotropization trajectories)")
    p.add_argument("--data-dir", type=str, default="cifar_data")
    p.add_argument("--tag", type=str, default="",
                   help="free-form arm label recorded in rows and resume keys "
                        "(lets multiple arms share one JSON without collisions)")
    p.add_argument("--out", type=str, default="lambda_ladder_results.json")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    width_desc = f"fixed n={args.fixed_n}" if args.fixed_n else f"n={args.gamma}d"
    print(f"device: {device} | arch: {args.arch} | param: {args.parametrization} "
          f"| depth: {args.depth} | dataset: {args.dataset} | {width_desc}")
    Xtr, Ytr, Xte, Yte = load_data(args.data_dir, args.dataset)
    num_classes = int(Ytr.max()) + 1

    results = []
    if os.path.isfile(args.out):
        results = json.load(open(args.out))

    def key(r):
        return (r["d"], r["lam"], r["seed"], r.get("n", -1), r.get("batch", 256),
                r.get("dataset", "cifar10"), r.get("depth", 3),
                r.get("param", "standard"), r.get("calib", False),
                r.get("opt", "sgd"), r.get("lr", 0.03), r.get("steps", 2500),
                r.get("probe", "linear"), r.get("tag", ""),
                r.get("arch", "mlp"))
    done = {key(r) for r in results}

    for seed in range(args.seeds):
        for d in args.dims:
            if args.widths:
                n_list = args.widths
            elif args.fixed_n:
                n_list = [args.fixed_n]
            else:
                n_list = [args.gamma * d]
            for n in n_list:
              for lam in args.lambdas:
                cfg = dict(d=d, lam=lam, seed=seed, n=n, batch=args.batch,
                           dataset=args.dataset, depth=args.depth,
                           param=args.parametrization,
                           calib=args.calibrate_scale, opt=args.optimizer,
                           lr=args.lr, steps=args.steps, probe=args.probe,
                           tag=args.tag, arch=args.arch)
                if key(cfg) in done:
                    continue
                t0 = time.time()
                r = run_config(d, lam, seed, n, Xtr, Ytr, Xte, Yte, args,
                               device, num_classes)
                r["minutes"] = (time.time() - t0) / 60
                results.append(r)
                json.dump(results, open(args.out, "w"), indent=1)
                print(f"d={d:4d} n={n:5d} lam={lam:7.2f} seed={seed} | "
                      f"acc={r['acc']:.4f} lin={r['acc_lin']:.4f} "
                      f"mlp={r['acc_mlp']:.4f} r_eff={r['r_eff']:6.1f}/{d} "
                      f"trace={r['trace']:8.1f} ({r['minutes']:.1f} min)")

    if args.widths:
        print(f"\n(TP5 widths mode: run plot_tp5.py --results {args.out} "
              f"for the loss-vs-lr figure)")
        return
    # ---- summary: lambda* per d for THIS arm's config ----
    sel = [r for r in results
           if r.get("dataset", "cifar10") == args.dataset
           and r.get("depth", 3) == args.depth
           and r.get("param", "standard") == args.parametrization
           and r.get("batch", 256) == args.batch
           and (r.get("n", -1) == args.fixed_n if args.fixed_n
                else r.get("n", -1) == args.gamma * r["d"])]
    print(f"\n===== lambda* per d ({args.dataset}, {args.parametrization}, "
          f"depth {args.depth}, B={args.batch}, {width_desc}) =====")
    print(f"{'d':>6} | " + " ".join(f"{l:>8.2f}" for l in args.lambdas) + " |  lambda*")
    for d in args.dims:
        accs = []
        for lam in args.lambdas:
            xs = [r["acc"] for r in sel if r["d"] == d and r["lam"] == lam]
            accs.append(np.mean(xs) if xs else float("nan"))
        best = (args.lambdas[int(np.nanargmax(accs))]
                if not all(np.isnan(a) for a in accs) else float("nan"))
        print(f"{d:>6} | " + " ".join(f"{a:8.4f}" for a in accs) + f" | {best:8.2f}")
    print("\nTheory: flat lambda* at proportional width; lambda* ~ sqrt(d) at fixed n.")

if __name__ == "__main__":
    main()
