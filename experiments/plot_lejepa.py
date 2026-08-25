"""Shared plotting for the demo_lejepa* notebook family.

Import functions and point them at a logs CSV (the notebooks' lejepa_*_logs.csv):

    from plot_lejepa import *
    plot_loss_panels('lejepa_vit_logs.csv')                 # TP5-style pred-vs-lr, one panel per arm
    plot_metric_vs_lr('lejepa_vit_logs.csv', 'r_eff')       # r_eff vs log2lr per width
    plot_metric_vs_lr('lejepa_vit_logs.csv', 'probe_acc')   # acc vs log2lr per width
    plot_health_ladder('lejepa_vit_logs.csv', d=128)        # r_eff (and acc) at best lr vs width
    plot_sweep_heatmap('lejepa_vit_logs.csv', d=128)        # lambda x lr r_eff heatmap (Step-0 rows)
    plot_trajectories('lejepa_vit_logs.csv', fit=True)      # r_eff vs epoch + fitted r_inf
    plot_basin_windows('lejepa_vit_logs.csv')               # 2%-of-min lr windows per width/arm

Or run everything applicable from the command line:

    python plot_lejepa.py lejepa_vit_logs.csv --out figs --d 128

Conventions (the family's figure standard): turbo per-width colors, no error
bands, final epoch per run, non-finite rows dropped (missing points = divergence,
as in TP5), y-ceiling filter instead of clipping.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

SWEEP_TAGS = ("lamsweep",)          # Step-0 rows; excluded from ladder figures
RUN_KEYS = ["model_type", "width", "lam", "log2lr"]


# ---------------------------------------------------------------- data
def load(csv):
    """Read a logs CSV; returns the full per-epoch dataframe."""
    df = pd.read_csv(csv) if isinstance(csv, str) else csv.copy()
    for k in RUN_KEYS:
        if k not in df.columns:
            df[k] = np.nan
    return df


def final_epoch(df):
    """Last epoch of each run (robust to runs of different lengths)."""
    keys = [k for k in RUN_KEYS if df[k].notna().any()]
    idx = df.groupby(keys, dropna=False).epoch.idxmax()
    return df.loc[idx]


def _ladder(df):
    return df[~df.model_type.str.contains("|".join(SWEEP_TAGS), na=False)]


def _sweep(df):
    return df[df.model_type.str.contains("|".join(SWEEP_TAGS), na=False)]


def _colors(values):
    values = sorted(values)
    span = max(len(values) - 1, 1)
    return {v: cm.turbo(0.10 + 0.80 * i / span) for i, v in enumerate(values)}


def _save(fig, out, name):
    if out:
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, name + ".png"), dpi=150, bbox_inches="tight")
        fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- panels
def plot_metric_vs_lr(csv, metric="train_pred", ceil=None, sharey=True, out=None):
    """One panel per arm: <metric> vs log2(lr), one curve per width (turbo).

    ceil filters values above a threshold (used for losses so divergence rows
    drop out and curves truncate mid-air); leave None for r_eff / accuracies.
    """
    fin = final_epoch(_ladder(load(csv)))
    fin = fin[np.isfinite(fin[metric])]
    if ceil is not None:
        fin = fin[fin[metric] < ceil]
    arms = sorted(fin.model_type.unique())
    colors = _colors(fin.width.unique())
    fig, axes = plt.subplots(1, len(arms), figsize=(5.5 * len(arms), 4.2),
                             sharey=sharey, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for w in sorted(fin.width.unique()):
            s = fin[(fin.model_type == arm) & (fin.width == w)].sort_values("log2lr")
            if len(s):
                ax.plot(s.log2lr, s[metric], marker="o", ms=4, lw=1.5,
                        color=colors[w], label=f"$n={int(w)}$")
        ax.set_title(arm, fontsize=11)
        ax.set_xlabel("$\\log_2$ learning rate")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0][0].set_ylabel(metric.replace("_", " "))
    axes[0][0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return _save(fig, out, f"{metric}_vs_lr")


def plot_loss_panels(csv, ceil=2.0, out=None):
    """The TP5 figure: final-epoch pred loss vs lr per arm."""
    return plot_metric_vs_lr(csv, "train_pred", ceil=ceil, out=out)


# ---------------------------------------------------------------- ladder health
def plot_health_ladder(csv, d=None, out=None):
    """r_eff (and probe_acc if present) at each arm's best-pred lr, vs width."""
    fin = final_epoch(_ladder(load(csv)))
    fin = fin[np.isfinite(fin.train_pred)]
    best = fin.loc[fin.groupby(["model_type", "width"]).train_pred.idxmin()]
    has_acc = "probe_acc" in best.columns and best.probe_acc.notna().any()
    ncols = 2 if has_acc else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4), squeeze=False)
    for arm in sorted(best.model_type.unique()):
        s = best[best.model_type == arm].sort_values("width")
        axes[0][0].plot(s.width, s.r_eff, marker="o", label=arm)
        if has_acc:
            axes[0][1].plot(s.width, s.probe_acc, marker="o", label=arm)
    axes[0][0].set_xscale("log", base=2)
    axes[0][0].set_xlabel("width $n$")
    axes[0][0].set_ylabel("$r_\\mathrm{eff}$ at best lr")
    if d:
        axes[0][0].axhspan(d / 3, d / 2, alpha=0.12, color="green",
                           label="healthy range")
    axes[0][0].legend(fontsize=8)
    axes[0][0].grid(alpha=0.25)
    if has_acc:
        axes[0][1].set_xscale("log", base=2)
        axes[0][1].set_xlabel("width $n$")
        axes[0][1].set_ylabel("probe accuracy at best lr")
        axes[0][1].grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, out, "health_ladder")


# ---------------------------------------------------------------- Step-0 heatmap
def plot_sweep_heatmap(csv, value="r_eff", d=None, out=None):
    """lambda x lr heatmap of the Step-0 sweep rows (final epoch per run).

    Bold cells sit inside the healthy range [d/3, d/2] (needs d); 'x' marks
    diverged/collapsed rows (non-finite value).
    """
    sw = final_epoch(_sweep(load(csv)))
    if not len(sw):
        raise ValueError("no Step-0 (lamsweep) rows in this CSV")
    piv = sw.pivot_table(index="lam", columns="log2lr", values=value,
                         aggfunc="mean", dropna=False)
    A = piv.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.2 * len(piv.columns) + 3,
                                    0.45 * len(piv.index) + 2))
    vmax = d / 2 if d else np.nanmax(A)
    im = ax.imshow(A, aspect="auto", cmap="viridis", origin="lower",
                   vmin=0, vmax=vmax)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "x", ha="center", va="center",
                        color="crimson", fontsize=11)
            else:
                inband = d and (d / 3 <= v <= d / 2)
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v < 0.6 * vmax else "black",
                        fontweight="bold" if inband else "normal")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{r:g}" for r in piv.index])
    ax.set_xlabel("$\\log_2$ learning rate")
    ax.set_ylabel("$\\lambda$")
    fig.colorbar(im, ax=ax, shrink=0.9, label=value)
    ax.set_title("Step-0 sweep" + (f" (bold = in [{d//3}, {d//2}])" if d else ""))
    fig.tight_layout()
    return _save(fig, out, f"sweep_heatmap_{value}")


# ---------------------------------------------------------------- trajectories
def fit_rinf(t, r, grid_pad=30.0, grid_step=0.25):
    """Fit r(t) = rinf - (rinf - r0) exp(-t/T); returns (rinf, T, R2)."""
    t, r = np.asarray(t, float), np.asarray(r, float)
    best = None
    for rinf in np.arange(r.max() + 0.5, r.max() + grid_pad, grid_step):
        y = np.log(rinf - r)
        A = np.polyfit(t, y, 1)
        res = y - np.polyval(A, t)
        r2 = 1 - res.var() / y.var()
        if best is None or r2 > best[2]:
            best = (rinf, -1 / A[0], r2)
    return best


def plot_trajectories(csv, metric="r_eff", by="lam", arm=None, fit=False,
                      fit_from=10, out=None):
    """<metric> vs epoch, one curve per <by> (lam or width); optional exp fit.

    fit=True overlays the fitted equilibrium (dashed) per curve and reports
    (r_inf, T) in the legend -- the equilibration diagnostic.
    """
    df = load(csv)
    df = df[df.model_type == arm] if arm else _sweep(df)
    if not len(df):
        df = _ladder(load(csv))
    colors = _colors(df[by].dropna().unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in sorted(df[by].dropna().unique()):
        g = (df[df[by] == v].groupby("epoch")[metric].mean()).dropna()
        label = f"{by}={v:g}"
        if fit and len(g[g.index >= fit_from]) > 5:
            rinf, T, _ = fit_rinf(g.index[g.index >= fit_from],
                                  g.values[g.index >= fit_from])
            ax.axhline(rinf, color=colors[v], lw=0.8, ls="--", alpha=0.5)
            label += f" ($r_\\infty$={rinf:.0f}, T={T:.0f})"
        ax.plot(g.index, g.values, color=colors[v], lw=1.5, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric.replace("_", " "))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, out, f"trajectories_{metric}")


# ---------------------------------------------------------------- basin windows
def basin_windows(csv, tol=0.02):
    """Per (arm, width): the set of lrs with pred <= (1+tol) * min. Returns dict."""
    fin = final_epoch(_ladder(load(csv)))
    fin = fin[np.isfinite(fin.train_pred)]
    wins = {}
    for (arm, w), g in fin.groupby(["model_type", "width"]):
        by = g.groupby("log2lr").train_pred.mean()
        wins[(arm, w)] = sorted(by[by <= (1 + tol) * by.min()].index)
    return wins


def plot_basin_windows(csv, tol=0.02, out=None):
    """Visual of the tol-of-min lr windows: one horizontal span per width per arm."""
    wins = basin_windows(csv, tol)
    arms = sorted({a for a, _ in wins})
    widths = sorted({w for _, w in wins})
    colors = _colors(widths)
    fig, axes = plt.subplots(1, len(arms), figsize=(5.5 * len(arms), 3.2),
                             sharex=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for i, w in enumerate(widths):
            lrs = wins.get((arm, w), [])
            if lrs:
                ax.plot([min(lrs), max(lrs)], [i, i], lw=6, color=colors[w],
                        solid_capstyle="butt")
                ax.plot(lrs, [i] * len(lrs), "o", ms=4, color=colors[w])
        ax.set_yticks(range(len(widths)), [f"$n={int(w)}$" for w in widths])
        ax.set_title(f"{arm}: {int(tol*100)}%-of-min basin", fontsize=10)
        ax.set_xlabel("$\\log_2$ learning rate")
        ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    return _save(fig, out, "basin_windows")


# ---------------------------------------------------------------- CLI
def plot_all(csv, out="figs", d=None, ceil=2.0):
    """Generate every figure applicable to this CSV; skips missing pieces."""
    made = []
    for name, fn in [
        ("loss panels", lambda: plot_loss_panels(csv, ceil=ceil, out=out)),
        ("r_eff vs lr", lambda: plot_metric_vs_lr(csv, "r_eff", out=out)),
        ("acc vs lr", lambda: plot_metric_vs_lr(csv, "probe_acc", out=out)),
        ("health ladder", lambda: plot_health_ladder(csv, d=d, out=out)),
        ("sweep heatmap", lambda: plot_sweep_heatmap(csv, d=d, out=out)),
        ("trajectories", lambda: plot_trajectories(csv, fit=True, out=out)),
        ("basin windows", lambda: plot_basin_windows(csv, out=out)),
    ]:
        try:
            fn()
            made.append(name)
        except (KeyError, ValueError, TypeError) as e:
            print(f"  skipped {name}: {e}")
        plt.close("all")
    print(f"wrote {len(made)} figures to {out}/: " + ", ".join(made))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("csv")
    p.add_argument("--out", default="figs")
    p.add_argument("--d", type=int, default=None,
                   help="embedding dim (enables healthy-range overlays)")
    p.add_argument("--ceil", type=float, default=2.0, help="loss plot ceiling")
    a = p.parse_args()
    plot_all(a.csv, out=a.out, d=a.d, ceil=a.ceil)
