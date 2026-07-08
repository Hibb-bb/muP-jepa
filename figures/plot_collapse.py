"""Shape-collapse figure (fig:collapse): the tuning curve L_n(eta) decomposes
into a width-free shape plus a width-dependent level.

(a) muP-classic: centered curves L_n - mean_eta L_n across widths -- visibly
    distorted (dispersion above seed noise), optimum walks.
(b) muP-full (lambda(n) rule): centered curves coincide to seed noise.
(c) sub-grid (parabola-fitted) argmin of log2-lr vs width for all arms, with
    least-squares trend: flat under the full recipe, drifting otherwise.

Reads the TP5-protocol results JSON (experiments/run_tp5_faithful.sh):
    python plot_collapse.py --results tp5_faithful.json
Writes collapse_check.pdf/.png next to this script and prints the
dispersion / trend table quoted in sec:shape.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def dead(r):
    return r.get("collapsed", False) or not np.isfinite(r.get("eval_loss", np.nan))


def surface(rows, param, tag, lr_min=0.0, lr_max=float("inf")):
    sub = [r for r in rows if r["param"] == param and r.get("tag", "") == tag]
    widths = sorted({r["n"] for r in sub})
    lrs = [lr for lr in sorted({r["lr"] for r in sub}) if lr_min <= lr <= lr_max]
    # stable subwindow: lrs with every width's seeds all alive
    win = [lr for lr in lrs if all(
        [r for r in sub if r["n"] == n and r["lr"] == lr] and
        all(not dead(r) for r in sub if r["n"] == n and r["lr"] == lr)
        for n in widths)]
    Lm = {(n, lr): np.mean([r["eval_pred"] for r in sub if r["n"] == n and r["lr"] == lr])
          for n in widths for lr in win}
    seeds = sorted({r["seed"] for r in sub})
    Ls = {(n, lr, s): np.mean([r["eval_pred"] for r in sub
                               if r["n"] == n and r["lr"] == lr and r["seed"] == s])
          for n in widths for lr in win for s in seeds}
    return widths, win, Lm, Ls, seeds


def argmin_quad(win, ys):
    x, y = np.log2(np.array(win)), np.array(ys)
    j = int(np.argmin(y))
    lo, hi = max(0, j - 1), min(len(x), j + 2)
    if hi - lo < 3:
        lo, hi = max(0, hi - 3), min(len(x), lo + 3)
    c = np.polyfit(x[lo:hi], y[lo:hi], 2)
    return -c[1] / (2 * c[0]) if c[0] > 0 else x[j]


def stats(widths, win, Lm, Ls, seeds):
    shapes = np.array([[Lm[(n, lr)] for lr in win] for n in widths])
    shapes -= shapes.mean(axis=1, keepdims=True)
    disp = np.sqrt(np.mean(np.var(shapes, axis=0)))
    reps = []
    for n in widths:
        a = np.array([Ls[(n, lr, seeds[0])] for lr in win])
        b = np.array([Ls[(n, lr, seeds[1])] for lr in win])
        a, b = a - a.mean(), b - b.mean()
        reps.append(np.mean((a - b) ** 2) / 2)
    noise = np.sqrt(np.mean(reps) / len(seeds))
    stars = np.array([argmin_quad(win, [Lm[(n, lr)] for lr in win]) for n in widths])
    x = np.log2(widths)
    sl, b0 = np.polyfit(x, stars, 1)
    se = np.sqrt(np.sum((stars - (sl * x + b0)) ** 2) / (len(x) - 2)
                 / np.sum((x - x.mean()) ** 2))
    return shapes, disp, noise, stars, sl, se, b0


ARMS = [("standard", "", "SP", "tab:blue"),
        ("mup", "", r"$\mu$P-classic", "tab:orange"),
        ("mup", "lam_scaled4", r"$\mu$P-full ($\lambda$ rule @4)", "tab:green"),
        ("mup", "lam_scaled16", r"$\mu$P-full ($\lambda$ rule @16)", "tab:red")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="tp5_faithful.json")
    p.add_argument("--lr-min", type=float, default=0.0,
                   help="restrict the analysis window (paper: 0.0005, the "
                        "basin; the deep-underfit edge has regime-dependent "
                        "width benefit, see rem:level)")
    p.add_argument("--lr-max", type=float, default=float("inf"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__) or ".",
                                                 "collapse_check"))
    args = p.parse_args()
    rows = [r for r in json.load(open(args.results)) if r.get("tag", "") != "lam_star"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
    res = {}
    for param, tag, name, _ in ARMS:
        widths, win, Lm, Ls, seeds = surface(rows, param, tag,
                                             args.lr_min, args.lr_max)
        res[(param, tag)] = (widths, win) + stats(widths, win, Lm, Ls, seeds)

    print(f"{'arm':28s} {'dispersion':>10s} {'noise':>7s} {'trend oct/dbl':>14s}")
    for param, tag, name, _ in ARMS:
        widths, win, shapes, disp, noise, stars, sl, se, b0 = res[(param, tag)]
        print(f"{name:28s} {disp:10.4f} {noise:7.4f} {sl:+9.3f}+-{se:.3f}")

    for ax, key, title in [(axes[0], ("mup", ""), r"(a) $\mu$P-classic: centered curves"),
                           (axes[1], ("mup", "lam_scaled4"),
                            r"(b) $\mu$P-full: centered curves")]:
        widths, win, shapes, disp, noise, *_ = res[key]
        colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(widths)))
        for i, n in enumerate(widths):
            ax.plot(win, shapes[i], "o-", ms=2.6, lw=1.4, color=colors[i],
                    label=f"$n={n}$")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"learning rate ($\log_2$ scale)")
        ax.set_ylabel(r"$L_n(\eta) - \bar L_n$")
        ax.set_title(title + f"\n(dispersion {disp:.4f}, seed noise {noise:.4f})",
                     fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    axes[1].legend(fontsize=7, ncol=2)

    ax = axes[2]
    for param, tag, name, col in ARMS:
        widths, win, shapes, disp, noise, stars, sl, se, b0 = res[(param, tag)]
        x = np.log2(widths)
        ax.plot(widths, stars, "o", ms=4, color=col)
        ax.plot(widths, sl * x + b0, "-", lw=1.3, color=col,
                label=f"{name}: {sl:+.2f}$\\pm${se:.2f} oct/dbl")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("backbone width $n$")
    ax.set_ylabel(r"fitted $\log_2 \eta^*$")
    ax.set_title("(c) optimum vs width", fontsize=10)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=140)
    print(f"saved {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
