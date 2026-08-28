# LeJEPA ViT transfer protocol

The demo notebooks define the manuscript's selection workflow. Production
training uses Stable Pretraining for orchestration and the pinned official
`lejepa` package for Epps--Pulley SIGReg.

The dependencies are pinned to:

- `galilai-group/stable-pretraining@9aa93f8b6153eebb73f57d4853ccf8a13d848310`
- `galilai-group/lejepa@c293d291ca87cd4fddee9d3fffe4e914c7272052`

## Loss definition

The local `PaperLeJEPA` subclass implements the paper's executable PyTorch
pseudocode for Equation 9 and `MINIMAL.md`:

```text
L = (1 - lambda) * prediction
    + lambda * mean_v SIGReg(Z[v, :, :])
```

Projections remain shaped `[views, batch, dimension]`. The official
`SlicingUnivariateTest` receives that tensor once, forms one empirical
characteristic function per view, and averages over views and random slices.
Tests compare both the fixed-tensor value and the complete projection gradient
against a direct implementation of the `MINIMAL.md` equations.

Historical runs made before this correction pooled `[views * batch, dimension]`
and used `prediction + lambda * SIGReg`. Their numerical lambda values are not
paper-lambda values and must not be mixed with the corrected sweep.

## Locked calibration configuration

- ViT-Tiny with the manuscript's muP initialization, attention, and LR rules
- ImageNet-1K
- two 224px global views and six 96px local views
- official timm backbone and official BN+ReLU projector
- SIGReg projector dimension `d = 64`
- official half-interval Epps--Pulley quadrature, `t_max = 5`, 17 points
- `M = 512` random slices
- batch size `B = 128`
- base learning rate `4e-4`
- AdamW and bf16 mixed precision
- 500 optimizer steps of linear warmup
- cosine horizon fixed to the full 100-epoch ImageNet run
- diagnostic stop at 5,000 optimizer steps

The cosine must not be compressed into the 5,000-step cutoff. With the full
horizon, the post-warmup LR is still approximately `4e-4` at step 5,000. This
prevents a nearly zero LR from faking rank equilibration and makes `final.ckpt`
a resumable prefix of the eventual 100-epoch run.

## Corrected one-LR lambda sweep

Every candidate runs for 5,000 steps:

```text
lambda in {0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.40}
```

The range contains the LeJEPA paper's recommended `0.05`, low-strength
controls, and the larger values needed because the historical pooled objective
cannot be converted exactly to the corrected per-view objective.

The manuscript calibration heuristic selects the smallest candidate satisfying:

1. final `r_eff` lies in `[d/3, d/2] = [21.3, 32]`;
2. each of the final three measurements changes by at most 5%;
3. covariance trace remains healthy; extreme eigenvalues are reported for
   manual review because no threshold has yet been justified;
4. the LR is still active and all losses are finite.

The rank band is a manuscript/muP calibration heuristic, not a condition stated
by the original LeJEPA paper. This one-LR experiment selects a provisional
reference lambda; a later LR sweep is required to test the stronger claim that
the equilibrium is LR-independent over the stable range.

## Loader selection and launch

`lejepa_loader_benchmark.sbatch` uses one H100 allocation, first warms the exact
data prefix, then measures:

```text
workers in {16, 24, 32}
prefetch_factor in {2, 4}
```

Median end-to-end steps/second is the primary statistic. Among configurations
within 2% of the best throughput, the analyzer prefers higher active-GPU sample
fraction and mean utilization, then fewer workers/lower prefetch as tie-breaks.
The dependent controller verifies the tested Git commit, `M = 512`, and the
paper loss before submitting the eight 5,000-step jobs.

Conceptually, launch with:

```bash
commit=$(git rev-parse HEAD)
loader_tag="paperloss-loader-$(date -u +%Y%m%dT%H%M%SZ)"
sweep_tag="paperloss-sweep-$(date -u +%Y%m%dT%H%M%SZ)"

loader_job=$(sbatch --parsable \
  --export=ALL,EXPECTED_COMMIT="$commit",RUN_TAG="$loader_tag",MAX_STEPS=300,M_SLICES=512 \
  experiments/slurm/lejepa_loader_benchmark.sbatch)

sbatch --dependency="afterok:$loader_job" \
  --export=ALL,EXPECTED_COMMIT="$commit",LOADER_TAG="$loader_tag",SWEEP_TAG="$sweep_tag" \
  experiments/slurm/sweep_after_loader.sbatch
```

After completion, filter selection by both tag and commit so historical runs
cannot enter the result:

```bash
python experiments/select_lejepa_lambda.py \
  /scratch/$USER/lejepa-official-runs \
  --m-slices 512 \
  --learning-rate 4e-4 \
  --run-name-contains "$sweep_tag" \
  --experiment-commit "$commit"
```

Each scientific run saves periodic full-state checkpoints every 500 steps,
`last.ckpt`, and `final.ckpt`. Stable Pretraining relocates the callback under
the output directory's `spt-cache/runs/.../checkpoints/` tree; use the path
reported by the selector rather than assuming `<output>/checkpoints`. To
continue a corrected run, pass its absolute checkpoint through `--resume-from`,
retain the same code/objective and 100-epoch scheduler horizon, and set
`--max-steps` to the new total stop step rather than the number of additional
steps. Never resume a historical pooled-loss checkpoint into the corrected
objective.

## Width transfer

The manuscript derives its scaling for the additive SIGReg coefficient. In the
paper's convex convention, transfer the odds rather than lambda itself. At fixed
batch size and projector dimension:

```text
odds_ref = lambda_ref / (1 - lambda_ref)
odds(n)  = odds_ref * sqrt(n_ref / n)
lambda(n) = odds(n) / (1 + odds(n))
```

For small lambda this is close to
`lambda(n) = lambda_ref * sqrt(n_ref / n)`, but the odds form is the exact
conversion between the additive and convex conventions. ViT-Tiny/Small/Base
test width transfer; ViT-Large also changes depth and is reported separately as
a stress test.
