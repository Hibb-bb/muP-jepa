"""Numerical exponent check for the P = (1/M) sum beta_m a_m a_m^T ensemble.

Predictions under test (manuscript + handoff):
  (P1) srank(P) = Theta(M) for M << d                          [eq:srank]
  (P2) ||P - E P||_F ~ 1/sqrt(M)  (M-slope -1/2), ~ 1/d (d-slope -1)
  (P3) ||P - E P||_*  : spike regime slope -1 in M for M <~ d,
                        shallower (-1/2) for M >> d
  (P4) SNR_F = ||E[P]_tf||_F / E||P - E P||_F ~ sqrt(M)/d
  (P5) cosine alignment cos(P, G_tf) — measure r-dependence:
       handoff heuristic says sqrt(M/r) (via SNR chain), test directly
  (P6) relative std of <P, G_tf>_F ~ 1/sqrt(M)  (scalar concentration, lemma 1b)

Setup: sigma^2 = 1, kappa = 1 (constants don't affect exponents).
G traceless rank-r: G = delta*(P_r - (r/d) I);  collapse: G = -sigma^2 * P_r.
E[P] exact: 2k[(2 Sig + tr(Sig) I)/(d(d+2)) - sigma^2 I / d].
"""
import numpy as np

rng = np.random.default_rng(42)
kappa, sig2 = 1.0, 1.0

def make_G(d, r, kind, delta=1.0):
    g = np.zeros(d)
    if kind == "traceless":
        g[:r] = delta
        g -= delta * r / d
    elif kind == "collapse":          # zero variance in r dims
        g[:r] = -sig2
    return g                          # diagonal of G

def EP_exact(d, gdiag):
    Sig = sig2 + gdiag                # diagonal of Sigma-hat
    return 2*kappa*((2*Sig + Sig.sum())/(d*(d+2)) - sig2/d)  # diagonal; off-diag = 0...
    # NOTE: E[P] = 2k[(2Sig + trSig I)/(d(d+2)) - sig2 I/d]; Sig diagonal => E[P] diagonal.

def sample_stats(d, M, gdiag, N=40):
    EPd = EP_exact(d, gdiag)                       # diagonal of E[P]
    EP_tf = EPd - EPd.mean()
    G_tf = gdiag - gdiag.mean()
    nG = np.linalg.norm(G_tf)
    out = dict(fluctF=[], fluctOp=[], srank=[], cosG=[], inner=[])
    for _ in range(N):
        A = rng.standard_normal((d, M))
        A /= np.linalg.norm(A, axis=0, keepdims=True)
        q = np.einsum('dm,dm->m', A, gdiag[:, None] * A)   # a^T G a
        beta = 2 * kappa * q
        P = (A * beta) @ A.T / M
        Pf = P - np.diag(EPd)
        fF = np.linalg.norm(Pf, 'fro')
        fO = np.linalg.norm(Pf, 2)
        nPF = np.linalg.norm(P, 'fro')
        nPO = np.linalg.norm(P, 2)
        P_tf_dot_G = np.trace(P @ np.diag(G_tf)) if False else np.sum(np.diag(P) * G_tf)
        out['fluctF'].append(fF)
        out['fluctOp'].append(fO)
        out['srank'].append((nPF/nPO)**2)
        out['cosG'].append(P_tf_dot_G / (nPF * nG))
        out['inner'].append(P_tf_dot_G)
    res = {k: np.mean(v) for k, v in out.items()}
    res['inner_std'] = np.std(out['inner'])
    res['inner_mean'] = np.mean(out['inner'])
    res['EPtf'] = np.linalg.norm(EP_tf)
    res['SNR_F'] = res['EPtf'] / res['fluctF']
    res['relstd'] = res['inner_std'] / abs(res['inner_mean'])
    return res

def fit_slope(xs, ys):
    lx, ly = np.log(xs), np.log(ys)
    return np.polyfit(lx, ly, 1)[0]

def sweep(name, configs, xkey):
    rows, xs = [], []
    for cfg in configs:
        d, M, r, kind = cfg
        gdiag = make_G(d, r, kind)
        s = sample_stats(d, M, gdiag)
        rows.append(s); xs.append(dict(d=d, M=M, r=r)[xkey])
    print(f"\n=== {name} (x = {xkey}) ===")
    hdr = f"{'x':>6} {'srank':>8} {'fluctF':>10} {'fluctOp':>10} {'SNR_F':>9} {'cosG':>9} {'relstd':>8}"
    print(hdr)
    for x, s in zip(xs, rows):
        print(f"{x:>6} {s['srank']:>8.1f} {s['fluctF']:>10.3e} {s['fluctOp']:>10.3e} "
              f"{s['SNR_F']:>9.4f} {s['cosG']:>9.4f} {s['relstd']:>8.3f}")
    xs = np.array(xs, float)
    for key in ['srank', 'fluctF', 'fluctOp', 'SNR_F', 'cosG', 'relstd']:
        ys = np.array([abs(s[key]) for s in rows])
        if np.all(ys > 0):
            print(f"  slope of {key:>8} vs {xkey}: {fit_slope(xs, ys):+.3f}")
    return xs, rows

# A) vs M at d=256, r=32, traceless   (expect srank +1 until M~d; fluctF -1/2; SNR +1/2)
Ms = [1, 4, 16, 64, 256, 1024]
sweep("A: vary M (d=256, r=32, traceless)", [(256, M, 32, "traceless") for M in Ms], "M")

# A') vs M, spike regime focus for op-norm (M << d): d=512
Ms2 = [1, 2, 4, 8, 16, 32]
sweep("A': vary M small (d=512, r=64, traceless) — op-norm spike regime",
      [(512, M, 64, "traceless") for M in Ms2], "M")

# B) vs d at M=16, r=d/8, traceless   (expect fluctF -1; SNR -1)
ds = [32, 64, 128, 256, 512]
sweep("B: vary d (M=16, r=d/8, traceless)", [(d, 16, d // 8, "traceless") for d in ds], "d")

# C) vs r at d=256, M=16, traceless, fixed per-direction delta=1
rs = [2, 8, 32, 128, 256]
sweep("C: vary r (d=256, M=16, traceless, delta=1)", [(256, 16, r, "traceless") for r in rs], "r")

# D) vs r, collapse-type gap (Sigma has zero variance in r dims)
rs2 = [2, 8, 32, 128, 255]
sweep("D: vary r collapse (d=256, M=16)", [(256, 16, r, "collapse") for r in rs2], "r")
