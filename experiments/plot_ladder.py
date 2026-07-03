"""Plot Phase-B lambda-ladder results (companion to ladder.py / lambda_ladder.py).

Reads the results JSON and produces a 4-panel figure:
  (a) linear-probe accuracy vs lambda, one curve per d (mean +/- std over seeds);
      'x' marks cells where at least one seed was unstable (diverged or collapsed)
  (b) lambda* vs d  -- THE crux plot: flat => ceiling-limited (cor:ceiling),
      drifting => budget-limited. Shows per-seed argmax scatter + references.
  (c) r_eff / d vs lambda per d  -- coordinate check (collapse at small lambda)
  (d) trace / (d*sigma^2) vs lambda per d -- trace-matching diagnostic;
      theory: the optimum should sit near trace ratio = 1.

NaN handling: rows with non-finite r_eff/trace (diverged runs) are excluded from
diagnostic means via nanmean; accuracy is always finite (chance for dead runs)
and is kept, so tuning curves honestly show the instability cliff.

Usage:
    python plot_ladder.py                            # reads lambda_ladder_results.json
    python plot_ladder.py --results results.json --out ladder_fig
"""
import argparse
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def is_unstable(r):
    """Diverged (non-finite diagnostics) or absorbed at total collapse."""
    reff = r.get("r_eff", float("nan"))
    return (not np.isfinite(reff)) or reff == 0.0 or r.get("collapsed", False)


def collect(results, key):
    """-> dims, lams, nanmean[d_i, lam_j], nanstd[d_i, lam_j] over seeds."""
    dims = sorted({r["d"] for r in results})
    lams = sorted({r["lam"] for r in results})
    mean = np.full((len(dims), len(lams)), np.nan)
    std = np.full((len(dims), len(lams)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN cells -> NaN
        for i, d in enumerate(dims):
            for j, lam in enumerate(lams):
                xs = [r[key] for r in results if r["d"] == d and r["lam"] == lam]
                if xs:
                    mean[i, j] = np.nanmean(xs)
                    std[i, j] = np.nanstd(xs)
    return dims, lams, mean, std


def unstable_fraction(results, dims, lams):
    frac = np.full((len(dims), len(lams)), np.nan)
    for i, d in enumerate(dims):
        for j, lam in enumerate(lams):
            rows = [r for r in results if r["d"] == d and r["lam"] == lam]
            if rows:
                frac[i, j] = np.mean([is_unstable(r) for r in rows])
    return frac


def lambda_star(results, dims, lams):
    """argmax of seed-mean acc per d, plus per-seed argmaxes for spread."""
    star, spread = [], []
    for d in dims:
        accs = [np.nanmean([r["acc"] for r in results
                            if r["d"] == d and r["lam"] == lam] or [np.nan])
                for lam in lams]
        star.append(lams[int(np.nanargmax(accs))] if not all(np.isnan(accs))
                    else np.nan)
        per_seed = []
        for s in sorted({r["seed"] for r in results if r["d"] == d}):
            sa = [([r["acc"] for r in results
                    if r["d"] == d and r["lam"] == lam and r["seed"] == s]
                   or [np.nan])[0] for lam in lams]
            if not all(np.isnan(sa)):
                per_seed.append(lams[int(np.nanargmax(sa))])
        spread.append(per_seed)
    return np.array(star, float), spread


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="lambda_ladder_results.json")
    p.add_argument("--out", default="ladder_fig")
    p.add_argument("--sigma2", type=float, default=1.0)
    p.add_argument("--where", nargs="*", default=[],
                   help="filter rows by config, e.g. --where dataset=cifar100 "
                        "param=mup depth=4 batch=256 n=1024")
    args = p.parse_args()

    results = json.load(open(args.results))
    for cond in args.where:
        k, v = cond.split("=", 1)
        try:
            v = float(v) if "." in v else int(v)
        except ValueError:
            pass
        results = [r for r in results if r.get(k) == v]
        print(f"filter {k}={v}: {len(results)} rows remain")
    print(f"{len(results)} runs, dims: {sorted({r['d'] for r in results})}, "
          f"seeds: {sorted({r['seed'] for r in results})}, "
          f"unstable rows: {sum(is_unstable(r) for r in results)}")

    dims, lams, acc_m, acc_s = collect(results, "acc")
    _, _, reff_m, _ = collect(results, "r_eff")
    _, _, tr_m, _ = collect(results, "trace")
    ufrac = unstable_fraction(results, dims, lams)
    star, spread = lambda_star(results, dims, lams)

    rng = np.random.default_rng(0)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(dims), 2)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # (a) accuracy vs lambda
    ax = axes[0, 0]
    for i, d in enumerate(dims):
        ax.errorbar(lams, acc_m[i], yerr=acc_s[i], marker="o", capsize=3,
                    color=colors[i], label=f"$d={d}$")
        for j, lam in enumerate(lams):     # mark cells with any unstable seed
            if np.isfinite(ufrac[i, j]) and ufrac[i, j] > 0:
                ax.plot(lam, acc_m[i, j], "x", color=colors[i], ms=12, mew=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("linear-probe accuracy")
    ax.set_title(r"(a) tuning curves ($\times$ = some seeds unstable)")
    ax.legend(fontsize=8)

    # (b) lambda* vs d -- the crux
    ax = axes[0, 1]
    for i, d in enumerate(dims):           # per-seed argmax scatter (jittered)
        for s in spread[i]:
            ax.plot(d * (1 + 0.05 * rng.standard_normal()), s, ".",
                    color=colors[i], alpha=0.45, ms=8)
    ok = np.isfinite(star)
    dims_arr = np.array(dims, float)
    ax.plot(dims_arr[ok], star[ok], "ko-", lw=2, label=r"$\lambda^*$ (argmax of mean)")
    if ok.any():
        ax.plot(dims_arr, np.full(len(dims), star[ok][0]), "--", color="tab:green",
                label="flat (ceiling-limited)")
        ax.plot(dims_arr, star[ok][0] * np.sqrt(dims_arr / dims_arr[ok][0]), ":",
                color="tab:red", label=r"$\propto\sqrt{d}$ (budget-limited)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$d$"); ax.set_ylabel(r"$\lambda^*$")
    ax.set_title(r"(b) $\lambda^*$ vs $d$ at proportional width")
    ax.legend(fontsize=8)

    # (c) effective-rank coordinate check
    ax = axes[1, 0]
    for i, d in enumerate(dims):
        ax.plot(lams, reff_m[i] / d, "o-", color=colors[i], label=f"$d={d}$")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$r_{\mathrm{eff}}(\hat\Sigma)/d$")
    ax.set_title("(c) coordinate check: collapse at small $\\lambda$")
    ax.legend(fontsize=8)

    # (d) trace-matching diagnostic
    ax = axes[1, 1]
    for i, d in enumerate(dims):
        ax.plot(lams, tr_m[i] / (d * args.sigma2), "o-", color=colors[i],
                label=f"$d={d}$")
        if np.isfinite(star[i]):           # mark the optimum on each curve
            j = lams.index(star[i])
            if np.isfinite(tr_m[i, j]):
                ax.plot(star[i], tr_m[i, j] / (d * args.sigma2), "k*", ms=14)
    ax.axhline(1.0, color="k", ls="--", lw=0.8,
               label=r"$\mathrm{tr}\,\hat\Sigma = d\sigma^2$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$\mathrm{tr}\,\hat\Sigma / (d\sigma^2)$")
    ax.set_title(r"(d) trace matching ($\star$ = $\lambda^*$ per $d$)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=130)
    print(f"saved {args.out}.pdf / .png")

    # console summaries
    print("\n d | lambda* | per-seed argmaxes")
    for i, d in enumerate(dims):
        print(f"{d:>4} | {star[i]:>7.2f} | {spread[i]}")
    print("\n unstable fraction per (d, lambda):")
    print("   d | " + " ".join(f"{l:>7.2f}" for l in lams))
    for i, d in enumerate(dims):
        print(f"{d:>4} | " + " ".join(
            f"{f:>7.2f}" if np.isfinite(f) else "      -" for f in ufrac[i]))


if __name__ == "__main__":
    main()
