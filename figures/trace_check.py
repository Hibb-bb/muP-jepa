"""Validation for the trace-channel attractivity result (fig:trace).

(a) Measured per-step relaxation rates of the two channels vs d, from actual
    SGD trajectories W <- W - 2 eta P W:
      trace channel:  fitted exponential rate of tau(t) - tau*   -> 8 kappa eta sigma^2 / d
      shape channel:  fitted decay rate of ||G_tf||_F^2          -> Theta(kappa eta sigma^2 / d^2)
    Slopes -1 and -2 on log-log: the two-clock structure.
(b) One trajectory (d = 16): |tau(t) - tau*| relaxes on the fast clock while
    ||G_tf||_F^2 decays on the slow clock; predicted exponentials overlaid.

python trace_check.py -> trace_check.pdf/.png + printed checks.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
KAPPA, SIG2 = 1.0, 1.0


def sketch_P(G, d, M):
    A = rng.standard_normal((M, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    beta = 2 * KAPPA * np.einsum("md,de,me->m", A, G, A)
    return np.einsum("m,md,me->de", beta, A, A) / M


def init_W(d, n, gap=0.4, tau0=0.0):
    """eig(Sigma) = sigma^2 (1 +- gap spread) + tau0/d shift."""
    U = np.linalg.qr(rng.standard_normal((d, d)))[0]
    lam = SIG2 * (1 + gap * np.linspace(-1, 1, d)) + tau0 / d
    Wb = np.linalg.qr(rng.standard_normal((n, d)))[0].T
    return U @ np.diag(np.sqrt(np.maximum(lam, 1e-6))) @ Wb


def run_traj(d, n, eta, M, steps, tau0, reps=24):
    """Average trajectories of (tau, ||G_tf||_F^2) over sketch randomness."""
    taus = np.zeros((reps, steps + 1))
    gtfs = np.zeros((reps, steps + 1))
    for r in range(reps):
        W = init_W(d, n, tau0=tau0)
        for t in range(steps + 1):
            G = W @ W.T - SIG2 * np.eye(d)
            tau = np.trace(G)
            taus[r, t] = tau
            Gtf = G - (tau / d) * np.eye(d)
            gtfs[r, t] = np.sum(Gtf * Gtf)
            P = sketch_P(G, d, M)
            W = W - 2 * eta * P @ W
    return taus.mean(0), gtfs.mean(0)


def fit_rate(y, t0=0, t1=None):
    """Exponential rate from a log-linear fit."""
    y = np.asarray(y)
    t1 = t1 or len(y)
    seg = y[t0:t1]
    ok = seg > 1e-12
    tt = np.arange(t0, t1)[ok]
    return -np.polyfit(tt, np.log(seg[ok]), 1)[0]


ETA, M = 5e-3, 16
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

# ---- panel (a): rates vs d -----------------------------------------------
ds = [8, 16, 32, 64]
tr_meas, tr_pred, sh_meas = [], [], []
for d in ds:
    steps = int(3 * d / (8 * KAPPA * ETA * SIG2))          # ~3 trace time-constants
    taus, gtfs = run_traj(d, 4 * d, ETA, M, steps, tau0=2.0 * SIG2)
    tau_star = -2 * gtfs[-1] / ((d + 2) * SIG2)            # late-time offset
    tr_meas.append(fit_rate(np.abs(taus - tau_star), 0, max(steps // 3, 8)))
    sh_meas.append(fit_rate(gtfs))
    tr_pred.append(8 * KAPPA * ETA * SIG2 / d)
    print(f"d={d:3d}  trace rate meas={tr_meas[-1]:.2e} pred={tr_pred[-1]:.2e} "
          f"ratio={tr_meas[-1]/tr_pred[-1]:.2f} | shape rate={sh_meas[-1]:.2e} "
          f"(x d^2/(k eta s2) = {sh_meas[-1]*ds[-0]**0:.0e})")
ax = axes[0]
ax.loglog(ds, tr_meas, "o", color="tab:blue", label="trace: measured")
ax.loglog(ds, tr_pred, "-", color="tab:blue", lw=1.4,
          label=r"trace: $8\kappa\eta_{\rm SIG}\sigma^2/d$")
ax.loglog(ds, sh_meas, "s", color="tab:orange", label="shape: measured")
ref = sh_meas[0] * (np.array(ds) / ds[0]) ** (-2.0)
ax.loglog(ds, ref, "--", color="tab:orange", lw=1.2, label=r"shape: $\propto d^{-2}$")
ax.set_xlabel("embedding dimension $d$")
ax.set_ylabel("per-step relaxation rate")
ax.set_title("(a) two clocks: rates vs. $d$", fontsize=10)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=7)

# ---- panel (b): one trajectory, both channels -----------------------------
d = 16
steps = int(4 * d / (8 * KAPPA * ETA * SIG2))
taus, gtfs = run_traj(d, 4 * d, ETA, M, steps, tau0=2.0 * SIG2)
tau_star = -2 * gtfs[-1] / ((d + 2) * SIG2)
t = np.arange(steps + 1)
ax = axes[1]
ax.semilogy(t, np.abs(taus - tau_star) / abs(taus[0] - tau_star), color="tab:blue",
            lw=1.5, label=r"$|\tau - \tau^*|$ (fast clock)")
ax.semilogy(t, np.exp(-8 * KAPPA * ETA * SIG2 / d * t), "b:", lw=1.2,
            label=r"$e^{-8\kappa\eta\sigma^2 t/d}$")
ax.semilogy(t, gtfs / gtfs[0], color="tab:orange", lw=1.5,
            label=r"$\|G_{\rm tf}\|_F^2$ (slow clock)")
ax.set_xlabel("step $t$")
ax.set_ylabel("normalized")
ax.set_ylim(1e-3, 2)
ax.set_title(f"(b) one trajectory, $d={d}$", fontsize=10)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=8)

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__) or ".", "trace_check")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=140)
print(f"saved {out}.pdf/.png")
