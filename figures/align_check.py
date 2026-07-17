"""Validation for the claims + binding-layer question (fig:align).

Instruments the ACTUAL experiment model (lambda_ladder.MLP, spectral init +
trace calibration, real CIFAR-like feature statistics simulated) at d fixed,
n swept:

(a) Alignment ratio of Claim 1, per layer:
        align_l := ||DW_l^SIG h_{l-1}|| / (||DW_l^SIG||_* ||h_{l-1}||)
    across n at fixed (d, M): claim = flat in n, level ~ sqrt(M/(d log M)).
(b) Alignment ratio vs M at fixed (d, n): claim ~ sqrt(M/(d log M)).
(c) Per-layer relative SIGReg force ||grad_l||_* / ||W_l||_* vs n at fixed d:
    which layer binds, and with what exponent (the regime audit, empirically).

python align_check.py -> align_check.pdf/.png + printed table.
"""
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__) or ".", "..", "experiments"))
from lambda_ladder import MLP, sigreg  # noqa: E402

torch.manual_seed(0)
D, B, DEPTH = 64, 256, 4
DIN = 3 * 28 * 28


def build(n, d=D):
    model = MLP(DIN, n, d, DEPTH, "mup", "sgd")
    x = torch.randn(B, DIN)                      # Theta(1)-coordinate inputs
    with torch.no_grad():                        # trace calibration (as in runs)
        z0 = model(x); z0 = z0 - z0.mean(0, keepdim=True)
        tr0 = (z0 ** 2).mean(0).sum().item()
        lins = [m for m in model.f if isinstance(m, torch.nn.Linear)]
        lins[-1].weight.mul_(np.sqrt(d / max(tr0, 1e-30)))
    return model, x


def sig_grads(model, x, M):
    z = model(x)
    loss = sigreg(z, M)
    model.zero_grad()
    loss.backward()
    lins = [m for m in model.f if isinstance(m, torch.nn.Linear)]
    return lins, [m.weight.grad.detach().clone() for m in lins]


def acts(model, x):
    hs = [x]
    h = x
    for m in model.f:
        h = m(h)
        if isinstance(m, torch.nn.Linear):
            hs.append(h.detach())
    # activations INTO each linear: x, relu outputs...
    ins, h = [x], x
    for m in model.f:
        if isinstance(m, torch.nn.Linear):
            ins.append(h.detach())
        h = m(h)
    return ins[1:1 + DEPTH] if len(ins) > DEPTH else ins[1:]


def measure(n, M, reps=6):
    al = np.zeros((reps, DEPTH)); rel = np.zeros((reps, DEPTH))
    for r in range(reps):
        torch.manual_seed(100 + r)
        model, x = build(n)
        lins, grads = sig_grads(model, x, M)
        # activations feeding each linear
        ins, h = [], x
        for m in model.f:
            if isinstance(m, torch.nn.Linear):
                ins.append(h.detach())
            h = m(h)
        for l in range(DEPTH):
            Gd, W, hin = grads[l], lins[l].weight.detach(), ins[l]
            hvec = hin[0]
            sp = torch.linalg.matrix_norm(Gd, 2).item()
            al[r, l] = (Gd @ hvec).norm().item() / max(sp * hvec.norm().item(), 1e-30)
            rel[r, l] = sp / torch.linalg.matrix_norm(W, 2).item()
    return al.mean(0), rel.mean(0)


ns = [128, 256, 512, 1024, 2048]
Ms = [4, 8, 16, 32, 64]
M0 = 16

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

# (a) alignment vs n
A = np.array([measure(n, M0)[0] for n in ns])
ax = axes[0]
for l in range(DEPTH):
    ax.semilogx(ns, A[:, l], "o-", lw=1.4,
                label=f"layer {l+1}" + (" (head)" if l == DEPTH - 1 else ""))
pred = np.sqrt(M0 / (D * np.log(M0)))
ax.axhline(pred, color="k", ls=":", lw=1.2,
           label=r"$\sqrt{M/(d\log M)}$")
ax.set_xlabel("width $n$ ($d=64$, $M=16$)")
ax.set_ylabel(r"alignment ratio $\alpha_\ell$")
ax.set_ylim(0, None)
ax.set_title("(a) Claim 1 coefficient: flat in $n$", fontsize=10)
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7)

# (b) alignment vs M (head layer), fixed n
n_fix = 512
AM = np.array([measure(n_fix, M)[0][-1] for M in Ms])
ax = axes[1]
ax.loglog(Ms, AM, "o-", color="tab:blue", lw=1.5, label="measured (head)")
ax.loglog(Ms, np.sqrt(np.array(Ms) / (D * np.log(np.maximum(Ms, 2)))), "k:",
          lw=1.2, label=r"$\sqrt{M/(d\log M)}$")
ax.loglog(Ms, np.sqrt(np.array(Ms) / D), "k--", lw=0.9, alpha=0.6,
          label=r"$\sqrt{M/d}$")
ax.set_xlabel(f"sketch count $M$ ($d=64$, $n={n_fix}$)")
ax.set_ylabel(r"alignment ratio $\alpha_L$")
ax.set_title("(b) coefficient vs. $M$", fontsize=10)
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7)

# (c) per-layer relative force vs n
R = np.array([measure(n, M0)[1] for n in ns])
ax = axes[2]
for l in range(DEPTH):
    ax.loglog(ns, R[:, l], "o-", lw=1.4,
              label=f"layer {l+1}" + (" (head)" if l == DEPTH - 1 else ""))
ref = R[0].max() * (np.array(ns) / ns[0]) ** 0.5
ax.loglog(ns, ref, "k:", lw=1.2, label=r"$\propto \sqrt{n}$")
ax.set_xlabel("width $n$ ($d=64$)")
ax.set_ylabel(r"$\|\nabla_{W_\ell} L_{\rm SIG}\|_* / \|W_\ell\|_*$")
ax.set_title("(c) which layer binds, and how fast", fontsize=10)
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7)

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__) or ".", "align_check")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=140)

print("\nalign ratio per layer (rows: n):")
for i, n in enumerate(ns):
    print(f"  n={n:5d}: " + " ".join(f"{a:.3f}" for a in A[i]) +
          f"   pred={pred:.3f}")
print("\nrelative force per layer (rows: n):")
for i, n in enumerate(ns):
    print(f"  n={n:5d}: " + " ".join(f"{r:.4f}" for r in R[i]))
sl = np.polyfit(np.log(ns), np.log(R[:, -1]), 1)[0]
sh = np.polyfit(np.log(ns), np.log(R[:, 1]), 1)[0]
print(f"\nfitted n-exponent: head {sl:+.2f} | hidden(2) {sh:+.2f}")
print(f"saved {out}.pdf/.png")
