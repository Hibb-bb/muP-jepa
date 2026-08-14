"""Figures from the demo_lejepa.ipynb ladder run.

Fig 1 (tp5_notebook.{png,pdf}): TP5-style pred-loss-vs-lr per width, SP vs
muP+rule, final-epoch, divergence-truncated, turbo per-width colors.
Fig 2 (lambda_window.{png,pdf}): r_eff heatmaps over the (lambda, lr) proxy
sweeps at M=16 vs M=64 -- the floor, the ceiling, and the healthy band
[d/3, d/2] (bold); the M=16/M=64 sweep values are the n=256 proxy runs of
2026-08-14 (hardcoded below; the notebook did not yet log M per row).

Usage: python plot_notebook_tp5.py [logs.csv] [outdir]
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

CSV = sys.argv[1] if len(sys.argv) > 1 else "lejepa_tp5_logs.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."

df = pd.read_csv(CSV)
fin = df[(df.epoch == df.epoch.max()) & np.isfinite(df.train_pred) & (df.train_pred < 2.0)]
widths = sorted(fin.width.unique())
colors = {n: cm.turbo(0.08 + 0.84 * i / (len(widths) - 1)) for i, n in enumerate(widths)}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, arm, title in [(axes[0], "SP", "SP (fixed $\\lambda=16$)"),
                       (axes[1], "muP+rule", "$\\mu$P + $\\lambda(n)$ rule ($\\lambda_{\\rm ref}=12$)")]:
    for n in widths:
        s = fin[(fin.model_type == arm) & (fin.width == n)].sort_values("log2lr")
        ax.plot(s.log2lr, s.train_pred, marker="o", ms=3.5, lw=1.4,
                color=colors[n], label=f"$n={n}$")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("$\\log_2$ learning rate")
    ax.grid(alpha=0.25, lw=0.5)
axes[0].set_ylabel("training prediction loss (final epoch)")
axes[0].legend(fontsize=7.5, ncol=2, framealpha=0.9)
fig.suptitle("LeJEPA depth-4 MLP, CIFAR-10, $d=64$, $B=256$, $M=64$ --- width ladder",
             fontsize=11, y=1.00)
fig.tight_layout()
fig.savefig(f"{OUT}/tp5_notebook.png", dpi=150, bbox_inches="tight")
fig.savefig(f"{OUT}/tp5_notebook.pdf", bbox_inches="tight")

# ---- proxy (lambda, lr) sweeps at n=256: r_eff, three lrs ----
lams16 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]
R16 = [[4.13, 4.72, 5.30], [7.10, 6.88, 7.55], [8.62, 9.36, 9.02], [10.78, 11.00, 9.62],
       [12.37, 11.50, 10.64], [13.27, 12.45, 11.42], [15.30, 13.89, 12.49], [16.88, 14.76, 10.38],
       [17.38, 16.37, 10.08], [19.19, 15.61, 5.45], [17.96, np.nan, np.nan], [21.24, 7.51, np.nan]]
lams64 = [1, 2, 4, 8, 10, 12, 16, 24, 32]
R64 = [[3.99, 4.26, 5.12], [7.15, 7.98, 8.06], [11.65, 11.76, 12.00], [17.39, 17.83, 17.38],
       [20.16, 20.04, 18.01], [21.29, 21.32, 19.69], [23.84, 21.60, 18.97], [28.16, 23.76, 11.41],
       [28.76, 21.73, np.nan]]
lrs = [-7.5, -6.75, -6.0]

fig2, axs = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, lams, R, ttl in [(axs[0], lams16, R16, "$M=16$"), (axs[1], lams64, R64, "$M=64$")]:
    A = np.array(R, dtype=float)
    im = ax.imshow(A, aspect="auto", cmap="viridis", vmin=0, vmax=32, origin="lower")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            if np.isnan(v):
                ax.text(j, i, "x", ha="center", va="center", color="crimson", fontsize=11)
            else:
                inband = 21 <= v <= 32
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if v < 18 else "black",
                        fontweight="bold" if inband else "normal", fontsize=8)
    ax.set_xticks(range(3), [f"{l}" for l in lrs])
    ax.set_yticks(range(len(lams)), [f"{l:g}" for l in lams])
    ax.set_xlabel("$\\log_2$ learning rate")
    ax.set_title(ttl, fontsize=11)
axs[0].set_ylabel("$\\lambda$")
cb = fig2.colorbar(im, ax=axs, shrink=0.85, label="$r_{\\rm eff}$ (final)")
cb.ax.axhspan(21, 32, color="none", ec="crimson", lw=2)
fig2.suptitle("The $\\lambda$ window at the proxy ($n=256$, $d=64$): floor, ceiling, healthy band "
              "($r_{\\rm eff}\\in[21,32]$, bold; x = divergence/collapse)", fontsize=10, y=0.99)
fig2.savefig(f"{OUT}/lambda_window.png", dpi=150, bbox_inches="tight")
fig2.savefig(f"{OUT}/lambda_window.pdf", bbox_inches="tight")
print("wrote tp5_notebook + lambda_window figures to", OUT)
