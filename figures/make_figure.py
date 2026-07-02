"""Generate figures/exponent_check.pdf for the simulation section.

Panels:
(a) srank(P) vs M — trace-matched (centered beta) vs collapse-type (offset beta),
    with M and M/(2 ln M) reference curves.  Tests the two-regime law
    srank = M <beta^2> / max beta^2.
(b) SNR_F vs M at fixed d, against sqrt(2M)/d.
(c) SNR_F vs d at fixed M, against sqrt(2M)/d.
(d) SNR_F vs r at fixed (d, M) — r-independence.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(123)
kappa, sig2 = 1.0, 1.0

def make_G(d, r, kind, delta=1.0):
    g = np.zeros(d)
    if kind == "traceless":
        g[:r] = delta
        g -= delta * r / d
    else:                      # collapse: zero variance in r dims
        g[:r] = -sig2
    return g

def EP_diag(d, gdiag):
    Sig = sig2 + gdiag
    return 2 * kappa * ((2 * Sig + Sig.sum()) / (d * (d + 2)) - sig2 / d)

def stats(d, M, gdiag, N=60):
    EPd = EP_diag(d, gdiag)
    EP_tf = EPd - EPd.mean()
    sr, fl = [], []
    for _ in range(N):
        A = rng.standard_normal((d, M))
        A /= np.linalg.norm(A, axis=0, keepdims=True)
        q = np.einsum('dm,dm->m', A, gdiag[:, None] * A)
        beta = 2 * kappa * q
        P = (A * beta) @ A.T / M
        sr.append((np.linalg.norm(P, 'fro') / np.linalg.norm(P, 2)) ** 2)
        fl.append(np.linalg.norm(P - np.diag(EPd), 'fro'))
    return np.mean(sr), np.linalg.norm(EP_tf) / np.mean(fl)

fig, axes = plt.subplots(2, 2, figsize=(9, 7))

# ---------------- (a) srank two regimes, d = 1024 ----------------
ax = axes[0, 0]
d = 1024
Ms = np.array([4, 16, 64, 128, 256])
sr_tm = [stats(d, M, make_G(d, 128, "traceless"), N=30)[0] for M in Ms]
sr_cl = [stats(d, M, make_G(d, 512, "collapse"), N=30)[0] for M in Ms]
ax.loglog(Ms, sr_tm, 'o-', label=r'trace-matched ($\langle\beta\rangle=0$)')
ax.loglog(Ms, sr_cl, 's-', label=r'collapse-type (offset $\beta$)')
ax.loglog(Ms, Ms, 'k:', label=r'$M$')
ax.loglog(Ms, Ms / (2 * np.log(Ms)), 'k--', label=r'$M/(2\ln M)$')
ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$\mathrm{srank}(P)$')
ax.set_title(r'(a) stable rank, $d=1024$')
ax.legend(fontsize=8)

# ---------------- (b) SNR vs M, d = 256 ----------------
ax = axes[0, 1]
d = 256
Ms = np.array([1, 4, 16, 64, 256])
snr = [stats(d, M, make_G(d, 32, "traceless"))[1] for M in Ms]
ax.loglog(Ms, snr, 'o-', label='measured')
ax.loglog(Ms, np.sqrt(2 * Ms) / d, 'k--', label=r'$\sqrt{2M}/d$')
ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$\mathrm{SNR}_F$')
ax.set_title(r'(b) SNR vs. $M$, $d=256$')
ax.legend(fontsize=8)

# ---------------- (c) SNR vs d, M = 16 ----------------
ax = axes[1, 0]
M = 16
ds = np.array([32, 64, 128, 256, 512])
snr = [stats(d, M, make_G(d, d // 8, "traceless"))[1] for d in ds]
ax.loglog(ds, snr, 'o-', label='measured')
ax.loglog(ds, np.sqrt(2 * M) / ds, 'k--', label=r'$\sqrt{2M}/d$')
ax.set_xlabel(r'$d$'); ax.set_ylabel(r'$\mathrm{SNR}_F$')
ax.set_title(r'(c) SNR vs. $d$, $M=16$')
ax.legend(fontsize=8)

# ---------------- (d) SNR vs r, d = 256, M = 16 ----------------
ax = axes[1, 1]
d, M = 256, 16
rs = np.array([2, 8, 32, 128])
snr = [stats(d, M, make_G(d, r, "traceless"))[1] for r in rs]
ax.semilogx(rs, snr, 'o-', label='measured')
ax.axhline(np.sqrt(2 * M) / d, color='k', ls='--', label=r'$\sqrt{2M}/d$')
ax.set_ylim(0, 0.05)
ax.set_xlabel(r'$r = \mathrm{rank}(G)$'); ax.set_ylabel(r'$\mathrm{SNR}_F$')
ax.set_title(r'(d) SNR vs. $r$: $r$-independence')
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig('/Users/hibb/muP-jepa/figures/exponent_check.pdf')
print("saved.")
print("panel (a) srank  trace-matched:", np.round(sr_tm, 1))
print("panel (a) srank  collapse     :", np.round(sr_cl, 1))
print("           M/(2lnM)           :", np.round(np.array([4,16,64,128,256]) / (2*np.log(np.array([4,16,64,128,256]))), 1))
