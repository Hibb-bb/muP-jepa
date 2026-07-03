"""4-panel figure for the layer-wise (general-l) verification.

(a) srank(J_l)/d vs d at muP init, l = 1,2,3       -> flat (path genericity)
(b) ||grad_l||_* vs d, l = 1 and l = L, loglog      -> slope -1/2 reference
(c) hidden/final ceiling ratio vs d                 -> flat at n/d = 2
(d) max-term ratio ||grad||/largest-term vs d       -> converges to 1
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
kappa, GAMMA, L = 1.0, 2, 4

def build(d, B):
    n = GAMMA * d
    widths = [n, n, n, n, d]
    Ws = [rng.standard_normal((widths[k+1], widths[k])) / np.sqrt(widths[k])
          for k in range(L)]
    H = [rng.standard_normal((widths[0], B))]
    for W in Ws:
        H.append(W @ H[-1])
    Z = H[-1]; Sig = (Z @ Z.T) / B; sig2 = np.trace(Sig) / d
    return widths, Ws, H, Sig, sig2

def J_of(Ws, l, d):
    Jl = np.eye(d)
    for k in range(L, l, -1):
        Jl = Jl @ Ws[k-1]
    return Jl

def sweep(ds):
    out = {d: dict(sr={1: [], 2: [], 3: []}, op={l: [] for l in range(1, L+1)},
                   ratio=[], ceil=[]) for d in ds}
    for d in ds:
        B, M = 2*d, 16
        N = 16 if d <= 512 else 8
        for _ in range(N):
            widths, Ws, H, Sig, sig2 = build(d, B)
            A = rng.standard_normal((d, M)); A /= np.linalg.norm(A, axis=0, keepdims=True)
            beta = 2*kappa*(np.einsum('dm,dm->m', A, Sig@A) - sig2)
            P = (A*beta) @ A.T / M
            ratios = []
            for l in range(1, L+1):
                Jl = J_of(Ws, l, d)
                Lam = H[l-1] @ H[l-1].T
                grad = (2/B) * Jl.T @ P @ Jl @ Ws[l-1] @ Lam
                op = np.linalg.norm(grad, 2)
                AL = Jl.T @ A
                VL = Lam @ (Ws[l-1].T @ AL)
                maxterm = (2/(B*M)) * np.max(np.abs(beta)
                            * np.linalg.norm(AL, axis=0) * np.linalg.norm(VL, axis=0))
                out[d]['op'][l].append(op)
                ratios.append(op/maxterm)
                if l < L:
                    out[d]['sr'][l].append(
                        (np.linalg.norm(Jl, 'fro')/np.linalg.norm(Jl, 2))**2 / d)
            out[d]['ratio'].append(np.mean(ratios))
            # ceilings: eta*_l = sqrt(n_l/n_{l-1}) / ||grad_l||; hidden l=1 vs final l=L
            c1 = np.sqrt(widths[1]/widths[0]) / out[d]['op'][1][-1]
            cL = np.sqrt(widths[L]/widths[L-1]) / out[d]['op'][L][-1]
            out[d]['ceil'].append(c1/cL)
    return out

ds = np.array([64, 128, 256, 512, 1024])
res = sweep(ds)

fig, axes = plt.subplots(2, 2, figsize=(9, 7))

# (a) srank(J_l)/d
ax = axes[0, 0]
for l, mk in zip([1, 2, 3], ['o', 's', '^']):
    ax.semilogx(ds, [np.mean(res[d]['sr'][l]) for d in ds], mk+'-',
                label=fr'$\ell={l}$ (path length {L-l})')
ax.set_ylim(0, 0.5)
ax.set_xlabel(r'$d$'); ax.set_ylabel(r'$\mathrm{srank}(J_\ell)/d$')
ax.set_title(r'(a) path genericity at $\mu$P init: $\mathrm{srank}(J_\ell)=\Theta(d)$')
ax.legend(fontsize=8)

# (b) ||grad_l|| vs d, loglog with -1/2 slope ref
ax = axes[0, 1]
for l, mk in zip([1, L], ['o', 's']):
    ops = np.array([np.mean(res[d]['op'][l]) for d in ds])
    ax.loglog(ds, ops, mk+'-', label=fr'$\ell={l}$' + (' (final)' if l == L else ' (hidden)'))
ref = np.mean(res[512]['op'][1]) * np.sqrt(512/ds)
ax.loglog(ds, ref, 'k--', label=r'$\propto d^{-1/2}$')
ax.set_xlabel(r'$d$'); ax.set_ylabel(r'$\|\nabla_{W_\ell}\mathcal{L}_{SIG}\|_*$')
ax.set_title(r'(b) layer-$\ell$ gradient norm ($n=B=2d$, $M=16$)')
ax.legend(fontsize=8)

# (c) ceiling ratio hidden/final
ax = axes[1, 0]
ax.semilogx(ds, [np.mean(res[d]['ceil']) for d in ds], 'o-', label='measured')
ax.axhline(GAMMA, color='k', ls='--', label=fr'$n/d = {GAMMA}$')
ax.set_ylim(0, 3.5)
ax.set_xlabel(r'$d$'); ax.set_ylabel(r'$\eta^{*,1}_{\mathrm{SIG}} / \eta^{*,L}_{\mathrm{SIG}}$')
ax.set_title(r'(c) hidden/final ceiling ratio: embedding layer binds')
ax.legend(fontsize=8)

# (d) max-term ratio
ax = axes[1, 1]
ax.semilogx(ds, [np.mean(res[d]['ratio']) for d in ds], 'o-', label='measured (mean over $\\ell$)')
ax.axhline(1.0, color='k', ls='--', label=r'$1$')
ax.set_ylim(0.9, 1.4)
ax.set_xlabel(r'$d$'); ax.set_ylabel(r'$\|\nabla\|_*\, /$ largest term')
ax.set_title(r'(d) max-term law under pullback')
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig('/Users/hibb/muP-jepa/figures/layerwise_check.pdf')
fig.savefig('/tmp/layerwise_check.png', dpi=110)
print("saved. summary:")
for d in ds:
    print(f" d={d:5d} srank/d={[round(np.mean(res[d]['sr'][l]),2) for l in [1,2,3]]}"
          f" op1={np.mean(res[d]['op'][1]):.3e} ceil={np.mean(res[d]['ceil']):.2f}"
          f" ratio={np.mean(res[d]['ratio']):.2f}")
