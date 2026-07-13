"""Validation for sec:progress (one-step gap contraction), fig:progress.

(a) Expected one-step contraction rate -E[delta ||G||_F^2] / (8 eta_sig) against
    the exact formula (2kappa/(d(d+2)))[2 tr G^3 + (2 sigma^2 + tau) g^2 +
    sigma^2 tau^2], across d, measured by actually applying the update
    DW = -2 eta P W at small eta (so the O(eta^2) term is exercised too).
(b) Why both healthy-state clauses are needed: contraction rate (normalized by
    its healthy-state value) along two one-parameter families approaching
    collapse. Trace-matched family: rate decays to zero but never goes
    negative (the floor dies, the sign does not). Off-trace family: rate
    crosses zero -- the expected step points AWAY from isotropy.

python progress_check.py  ->  progress_check.pdf/.png + printed checks.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
KAPPA, SIG2 = 1.0, 1.0


def sketch_P(G, d, M, kappa=KAPPA):
    A = rng.standard_normal((M, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    beta = 2 * kappa * np.einsum("md,de,me->m", A, G, A)
    return np.einsum("m,md,me->de", beta, A, A) / M


def exact_rate(G, d, kappa=KAPPA, sig2=SIG2):
    """E[tr(G Sigma P)] via the fourth-moment identity."""
    tau, g2 = np.trace(G), np.sum(G * G)
    return (2 * kappa / (d * (d + 2))) * (
        2 * np.trace(G @ G @ G) + (2 * sig2 + tau) * g2 + sig2 * tau ** 2)


def measured_rate(W, d, eta=1e-4, M=8, reps=4000):
    """-E[delta ||G||_F^2] / (8 eta) from actually applying DW = -2 eta P W."""
    Sig = W @ W.T
    G = Sig - SIG2 * np.eye(d)
    g0 = np.sum(G * G)
    acc = 0.0
    for _ in range(reps):
        P = sketch_P(G, d, M)
        W1 = W - 2 * eta * P @ W
        G1 = W1 @ W1.T - SIG2 * np.eye(d)
        acc += np.sum(G1 * G1) - g0
    return -(acc / reps) / (8 * eta)


def healthy_W(d, n, gap=0.5):
    """Spectral-init-like W rescaled so eig(Sigma) in [1-gap, 1+gap]."""
    U = np.linalg.qr(rng.standard_normal((d, d)))[0]
    lam = SIG2 + gap * SIG2 * np.linspace(-1, 1, d)   # traceless-ish gap
    lam -= (lam.mean() - SIG2)                        # exact trace match
    S = np.sqrt(lam)
    Wb = rng.standard_normal((d, n)) / np.sqrt(n)
    Q = np.linalg.qr(Wb.T)[0].T                       # d x n, orthonormal rows
    return U @ np.diag(S) @ Q


fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

# ---- panel (a): rate vs d ------------------------------------------------
ds = [4, 8, 16, 32, 64]
meas, pred = [], []
for d in ds:
    W = healthy_W(d, 4 * d)
    G = W @ W.T - SIG2 * np.eye(d)
    g2 = np.sum(G * G)
    meas.append(measured_rate(W, d) / g2)
    pred.append(exact_rate(G, d) / g2)
    # eigen-form identity check: E = (4k/(d(d+2)))[sum l^2 s^2 + (tau/2) sum l s^2]
    lam = np.linalg.eigvalsh(G); s2 = lam + SIG2; tau = lam.sum()
    eig_form = (4 * KAPPA / (d * (d + 2))) * (
        np.sum(lam**2 * s2) + 0.5 * tau * np.sum(lam * s2))
    assert abs(eig_form - exact_rate(G, d)) < 1e-10 * abs(eig_form)
    print(f"d={d:3d}  measured={meas[-1]:.5e}  exact={pred[-1]:.5e}  "
          f"ratio={meas[-1]/pred[-1]:.3f}  (eigen-form OK)")
ax = axes[0]
ax.loglog(ds, meas, "o", ms=6, color="tab:blue", label="measured (one SGD step)")
ax.loglog(ds, pred, "-", lw=1.5, color="tab:blue", label="exact formula")
ref = pred[0] * (np.array(ds) / ds[0]) ** (-2.0)
ax.loglog(ds, ref, "k:", lw=1, label=r"$\propto d^{-2}$")
ax.set_xlabel("embedding dimension $d$")
ax.set_ylabel(r"$-\mathbb{E}[\delta\|G\|_F^2]\,/\,(8\eta_{\mathrm{SIG}}\|G\|_F^2)$")
ax.set_title("(a) contraction rate vs. $d$", fontsize=10)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=8)

# ---- panel (b): necessity of the healthy state ---------------------------
d = 8
xs = np.linspace(0.02, 0.999, 60)
tm, ot = [], []
for x in xs:
    # trace-matched family: one direction collapsing, trace repaired elsewhere
    lam = np.full(d, SIG2)
    lam[0] = SIG2 * (1 - x)                 # s_min^2 -> 0
    lam[1:] += SIG2 * x / (d - 1)           # keep tr Sigma = d sigma^2
    G = np.diag(lam - SIG2)
    tm.append(exact_rate(G, d) / max(np.sum(G * G), 1e-12))
    # off-trace family: one inflated direction hoards variance, rest collapse;
    # the coherent re-inflation force then GROWS the inflated direction's gap
    lam2 = np.full(d, SIG2 * (1 - x)); lam2[0] = 2 * SIG2
    G2 = np.diag(lam2 - SIG2)
    ot.append(exact_rate(G2, d) / max(np.sum(G2 * G2), 1e-12))
ax = axes[1]
ax.plot(xs, np.array(tm) / tm[1], "-", color="tab:green", lw=1.6,
        label="trace-matched: floor decays, sign safe")
ax.plot(xs, np.array(ot) / ot[1], "-", color="tab:red", lw=1.6,
        label="off-trace: contraction reverses")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(r"collapse parameter $x$  ($s_{\min}^2 = (1-x)\sigma^2$)")
ax.set_ylabel(r"normalized $\mathbb{E}[\mathrm{tr}(G\hat\Sigma P)]/\|G\|_F^2$")
ax.set_title("(b) both healthy-state clauses are needed", fontsize=10)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=8, loc="lower left")

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__) or ".", "progress_check")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=140)
print(f"saved {out}.pdf/.png")
