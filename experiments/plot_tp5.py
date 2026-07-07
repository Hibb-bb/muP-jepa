"""TP5-style figure: SSL loss vs. learning rate across backbone widths.

Faithful to the muP MLP protocol (microsoft/mup examples/MLP): fixed embedding
dimension d (the analogue of their fixed 10-class readout), backbone width n
swept over a wide ladder, dense log-spaced lr grid. One panel per arm, one
curve per width; star = per-width optimum; missing points = all seeds died.

Default y-axis is eval_pred, NOT the composite SSL loss: sigreg() omits the
constant self-term of the CF distance, so eval_sig sits at ~-1.41 at the
Gaussian fixed point and eval_loss ~ eval_pred - 1.41*lambda. Arms (and, in
the lambda-scaled arm, widths) use different lambda, so composite-loss
comparisons only measure the -1.41*lambda offset. eval_pred and probe acc
are the lambda-free, cross-arm-comparable metrics.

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
    p.add_argument("--metric", default="eval_pred",
                   help="y-axis field: eval_pred (default; lambda-free) | eval_loss | acc | acc_lin | acc_mlp")
    p.add_argument("--style", choices=["diag", "paper"], default="diag",
                   help="diag: stars/error bars/dead-x markers; paper: bare mean lines (TP5 look)")
    p.add_argument("--cmap", default=None,
                   help="colormap for the width curves (default: viridis for diag, turbo for paper)")
    p.add_argument("--exclude-tags", default="",
                   help="comma-separated tags to drop, e.g. lam_scaled16 for the 3-panel main figure")
    p.add_argument("--sharey", choices=["none", "row", "all"], default="all",
                   help="share the y-axis across panels (TP5-style; diverging "
                        "curves run off the top). 'none' restores per-panel axes")
    p.add_argument("--ymax", type=float, default=None,
                   help="explicit shared y-axis top (default: auto-cap at "
                        "1.3x the 90th percentile of plotted means)")
    args = p.parse_args()
    paper = args.style == "paper"

    rows = json.load(open(args.results))
    higher_better = args.metric.startswith("acc")

    def arm_of(r):
        return (r.get("opt", "sgd"), r["param"], r.get("tag", ""))
    ARM_NAMES, order = {}, {}
    for opt in ("sgd", "adamw"):
        ARM_NAMES.update({
            (opt, "standard", ""): "SP (nothing scaled)",
            (opt, "mup", ""): r"$\mu$P-classic ($\lambda$ fixed = 4)",
            (opt, "mup", "lam_scaled4"):
                r"$\mu$P-full, $\lambda(n)=4\sqrt{256/n}$",
            (opt, "mup", "lam_scaled16"):
                r"$\mu$P-full, $\lambda(n)=16\sqrt{256/n}$"})
        order.update({(opt, "standard", ""): 0, (opt, "mup", ""): 1,
                      (opt, "mup", "lam_scaled4"): 2,
                      (opt, "mup", "lam_scaled16"): 3})
    # lam_star rows are the lambda*-shift mini-sweep (many lambdas, one lr) --
    # not an lr-transfer arm; analyzed separately.
    rows = [r for r in rows if r.get("tag", "") != "lam_star"]
    drop = {t for t in args.exclude_tags.split(",") if t}
    rows = [r for r in rows if r.get("tag", "") not in drop]
    arms = sorted({arm_of(r) for r in rows}, key=lambda a: order.get(a, 99))
    ncol = 2 if len(arms) == 4 else min(3, len(arms))
    nrow = int(np.ceil(len(arms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.3 * nrow),
                             squeeze=False,
                             sharey={"none": False, "row": "row",
                                     "all": True}[args.sharey])
    for ai, arm in enumerate(arms):
            ax = axes[ai // ncol][ai % ncol]
            opt, param, tag = arm
            sub = [r for r in rows if arm_of(r) == arm]
            if not sub:
                ax.axis("off")
                continue
            widths = sorted({r["n"] for r in sub})
            lrs = sorted({r["lr"] for r in sub})
            cmap = plt.get_cmap(args.cmap or ("turbo" if paper else "viridis"))
            colors = cmap(np.linspace(0.05 if paper else 0.1,
                                      0.95 if paper else 0.88, len(widths)))
            for i, n in enumerate(widths):
                xs, m, s = [], [], []
                for lr in lrs:
                    vals = [r[args.metric] for r in sub
                            if r["n"] == n and r["lr"] == lr and not dead(r)]
                    npart = sum(1 for r in sub if r["n"] == n and r["lr"] == lr and dead(r))
                    if vals:
                        xs.append(lr); m.append(np.mean(vals)); s.append(np.std(vals))
                        if npart and not paper:
                            ax.plot(lr, np.mean(vals), "x", color=colors[i], ms=9, mew=2)
                if not xs:
                    continue
                if paper:
                    ax.plot(xs, m, marker="o", ms=2.8, lw=1.7, color=colors[i],
                            label=f"$n={n}$")
                else:
                    ax.errorbar(xs, m, yerr=s, marker="o", ms=4.5, capsize=2.5,
                                color=colors[i], lw=1.4, label=f"$n={n}$")
                    j = int(np.argmax(m)) if higher_better else int(np.argmin(m))
                    ax.plot(xs[j], m[j], "*", color=colors[i], ms=16,
                            markeredgecolor="k", markeredgewidth=0.6, zorder=5)
            ax.set_xscale("log", base=2)
            ax.set_xlabel(r"learning rate ($\log_2$ scale)")
            YLAB = {"eval_pred": "prediction loss", "eval_loss": "SSL loss",
                    "acc_lin": "linear-probe accuracy", "acc_mlp": "MLP-probe accuracy",
                    "acc": "probe accuracy"}
            if args.sharey == "none" or ai % ncol == 0:
                ax.set_ylabel(YLAB.get(args.metric, args.metric.replace("_", " "))
                              if paper else args.metric.replace("_", " "))
            name = ARM_NAMES.get(arm, f"{opt}/{param}/{tag or 'default'}")
            ax.set_title(f"{opt.upper()}: {name}")
            if paper:
                ax.grid(alpha=0.25, lw=0.5)
                if ai == 0:
                    ax.legend(fontsize=8, ncol=2, framealpha=0.9)
            else:
                ax.legend(fontsize=7, ncol=2)
    for ai in range(len(arms), nrow * ncol):
        axes[ai // ncol][ai % ncol].axis("off")

    if args.sharey != "none":
        # shared limits: cap the top so divergence spikes run off the frame
        # (TP5-style) instead of compressing the U's
        def panel_vals(arm):
            sub = [r for r in rows if arm_of(r) == arm and not dead(r)]
            groups = {}
            for r in sub:
                groups.setdefault((r["n"], r["lr"]), []).append(r[args.metric])
            return [float(np.mean(v)) for v in groups.values()]
        by_row = {}
        for ai, arm in enumerate(arms):
            ri = ai // ncol if args.sharey == "row" else 0
            by_row.setdefault(ri, []).extend(panel_vals(arm))
        for ri, vals in by_row.items():
            if not vals:
                continue
            lo, hi = min(vals), max(vals)
            if higher_better:
                bot, top = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
            else:
                top = args.ymax if args.ymax else \
                    min(hi * 1.05, float(np.percentile(vals, 90)) * 1.3)
                bot = lo - 0.06 * (top - lo)
            ax0 = axes[ri][0] if args.sharey == "row" else axes[0][0]
            ax0.set_ylim(bot, top)

    if paper:
        fig.tight_layout()
    else:
        fig.suptitle("LeJEPA, fixed embedding $d$, backbone width ladder "
                     r"($\star$ = per-width optimum; missing = diverged)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=130)
    print(f"saved {args.out}.png / .pdf")

    # lr* table
    print(f"\nlr* per width (metric = {args.metric}):")
    if True:
        for arm in arms:
            sub = [r for r in rows if arm_of(r) == arm]
            opt, param, tag = arm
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
            print(f"  {opt}/{param}/{tag or 'default'}: " +
                  "  ".join(f"n={n}:{s:g}" for n, s in zip(widths, stars)))

    # boundary figure: stability edge and lr* vs width, log-log.
    # This is the discriminator the lr-sweep panels obscure: cor:ceiling at
    # fixed d predicts slope -1/2 for the fixed-lambda muP arm, slope 0 once
    # the lambda(n) rule is applied. Boundary = max lr with ALL seeds alive
    # (grid is 2x-spaced, so each point carries ~1-step resolution).
    figB, axB = plt.subplots(1, 1, figsize=(6.2, 4.6))
    cyc = plt.cm.tab10(np.linspace(0, 1, 10))
    print("\nstability boundary (max lr, all seeds alive) and fitted slopes:")
    for ci, arm in enumerate(arms):
        sub = [r for r in rows if arm_of(r) == arm]
        opt, param, tag = arm
        widths = sorted({r["n"] for r in sub})
        lrs = sorted({r["lr"] for r in sub})
        bound, star = [], []
        for n in widths:
            alive_all = [lr for lr in lrs
                         if all(not dead(r) for r in sub if r["n"] == n and r["lr"] == lr)]
            bound.append(max(alive_all) if alive_all else np.nan)
            best, best_v = np.nan, None
            for lr in lrs:
                vals = [r[args.metric] for r in sub
                        if r["n"] == n and r["lr"] == lr and not dead(r)]
                if not vals:
                    continue
                v = np.mean(vals)
                if best_v is None or (v > best_v if higher_better else v < best_v):
                    best, best_v = lr, v
            star.append(best)
        name = ARM_NAMES.get(arm, f"{opt}/{param}/{tag or 'default'}")
        axB.plot(widths, bound, "o-", color=cyc[ci], lw=1.6, label=f"{name}: boundary")
        axB.plot(widths, star, "s--", color=cyc[ci], lw=1.1, ms=4, alpha=0.65,
                 label=f"{name}: lr*")
        ok = np.isfinite(np.log(bound))
        if ok.sum() >= 3:
            sl = np.polyfit(np.log(np.array(widths)[ok]), np.log(np.array(bound)[ok]), 1)[0]
            print(f"  {opt}/{param}/{tag or 'default'}: boundary slope {sl:+.2f} "
                  f"(ceiling law: -0.50 fixed-lambda, 0.00 with lambda(n) rule)")
    ns = np.array(sorted({r['n'] for r in rows}), dtype=float)
    axB.plot(ns, 0.032 * np.sqrt(512 / ns), "k:", lw=1,
             label=r"$\propto n^{-1/2}$ guide")
    axB.set_xscale("log", base=2); axB.set_yscale("log", base=2)
    axB.set_xlabel("backbone width $n$"); axB.set_ylabel("learning rate")
    axB.set_title("stability boundary and optimum vs width (fixed $d$)")
    axB.legend(fontsize=7)
    figB.tight_layout()
    for ext in ("png", "pdf"):
        figB.savefig(f"{args.out}_boundary.{ext}", dpi=130)
    print(f"saved {args.out}_boundary.png / .pdf")


if __name__ == "__main__":
    main()
