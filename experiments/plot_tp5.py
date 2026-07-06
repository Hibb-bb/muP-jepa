"""TP5-style figure: SSL loss vs. learning rate across backbone widths.

Faithful to the muP MLP protocol (microsoft/mup examples/MLP): fixed embedding
dimension d (the analogue of their fixed 10-class readout), backbone width n
swept over a wide ladder, dense log-spaced lr grid, y = end-of-training SSL
loss. Left panel muP, right panel standard; one curve per width; star = per-
width optimum; missing points = all seeds diverged.

Meant to be called right after run_tp5_faithful.sh finishes:
    python plot_tp5.py --results tp5_faithful.json --out tp5_faithful
Emits <out>.png / <out>.pdf and prints the lr* table.
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def dead(r):
    return r.get("collapsed", False) or not np.isfinite(r.get("eval_loss", np.nan))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="tp5_faithful.json")
    p.add_argument("--out", default="tp5_faithful")
    p.add_argument("--metric", default="eval_loss",
                   help="y-axis field: eval_loss (default) | eval_pred | acc | acc_lin | acc_mlp")
    args = p.parse_args()

    rows = json.load(open(args.results))
    opts = sorted({r.get("opt", "sgd") for r in rows})
    params = [pp for pp in ["mup", "standard"] if any(r["param"] == pp for r in rows)]
    higher_better = args.metric.startswith("acc")

    fig, axes = plt.subplots(len(opts), len(params),
                             figsize=(5.5 * len(params), 4.2 * len(opts)),
                             squeeze=False)
    for oi, opt in enumerate(opts):
        for pi, param in enumerate(params):
            ax = axes[oi][pi]
            sub = [r for r in rows if r["param"] == param and r.get("opt", "sgd") == opt]
            if not sub:
                ax.axis("off")
                continue
            widths = sorted({r["n"] for r in sub})
            lrs = sorted({r["lr"] for r in sub})
            colors = plt.cm.viridis(np.linspace(0.1, 0.88, len(widths)))
            for i, n in enumerate(widths):
                xs, m, s = [], [], []
                for lr in lrs:
                    vals = [r[args.metric] for r in sub
                            if r["n"] == n and r["lr"] == lr and not dead(r)]
                    npart = sum(1 for r in sub if r["n"] == n and r["lr"] == lr and dead(r))
                    if vals:
                        xs.append(lr); m.append(np.mean(vals)); s.append(np.std(vals))
                        if npart:
                            ax.plot(lr, np.mean(vals), "x", color=colors[i], ms=9, mew=2)
                if not xs:
                    continue
                ax.errorbar(xs, m, yerr=s, marker="o", ms=4.5, capsize=2.5,
                            color=colors[i], lw=1.4, label=f"$n={n}$")
                j = int(np.argmax(m)) if higher_better else int(np.argmin(m))
                ax.plot(xs[j], m[j], "*", color=colors[i], ms=16,
                        markeredgecolor="k", markeredgewidth=0.6, zorder=5)
            ax.set_xscale("log", base=2)
            ax.set_xlabel(r"learning rate ($\log_2$ scale)")
            ax.set_ylabel(args.metric.replace("_", " "))
            nice = {"mup": r"$\mu$P", "standard": "standard (SP)"}[param]
            ax.set_title(f"{opt.upper()} + {nice}")
            ax.legend(fontsize=7, ncol=2)

    fig.suptitle("LeJEPA, fixed embedding $d$, backbone width ladder "
                 r"($\star$ = per-width optimum; missing = diverged)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=130)
    print(f"saved {args.out}.png / .pdf")

    # lr* table
    print(f"\nlr* per width (metric = {args.metric}):")
    for opt in opts:
        for param in params:
            sub = [r for r in rows if r["param"] == param and r.get("opt", "sgd") == opt]
            if not sub:
                continue
            widths = sorted({r["n"] for r in sub})
            lrs = sorted({r["lr"] for r in sub})
            stars = []
            for n in widths:
                best, best_v = float("nan"), None
                for lr in lrs:
                    vals = [r[args.metric] for r in sub
                            if r["n"] == n and r["lr"] == lr and not dead(r)]
                    if not vals:
                        continue
                    v = np.mean(vals)
                    if best_v is None or (v > best_v if higher_better else v < best_v):
                        best, best_v = lr, v
                stars.append(best)
            print(f"  {opt}/{param}: " +
                  "  ".join(f"n={n}:{s:g}" for n, s in zip(widths, stars)))


if __name__ == "__main__":
    main()
