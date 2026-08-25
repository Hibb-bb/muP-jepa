# LeJEPA ViT transfer protocol

The demo notebooks define the selection workflow. Production training imports
the official LeJEPA implementation and runs through `lejepa_pretrain.py` under
SLURM.

The dependencies are pinned to:

- `galilai-group/stable-pretraining@9aa93f8b6153eebb73f57d4853ccf8a13d848310`
- `galilai-group/lejepa@c293d291ca87cd4fddee9d3fffe4e914c7272052`

## Locked LeJEPA configuration

- released `stable-pretraining` loss: `prediction + lambda * SIGReg`
- two 224px global views and six 96px local views
- official timm backbone and official BN+ReLU projector
- SIGReg projector dimension `d = 64`
- official `lejepa` Epps-Pulley/Slicing implementation
- `M = 1024` random slices and 17 quadrature points for the locked reference;
  the focused calibration below explicitly tests `M = 512`
- AdamW, bf16, linear warmup, then cosine decay
- ImageNet-1K final horizon: 100 epochs

The initial Imagenette job is an integration test. It verifies memory use,
logging, W&B, trace calibration, and the effective-rank calculation. Its
selected lambda is not an ImageNet-1K result.

## Reference selection

At ViT-Ti, sweep paper-lambda over
`{0.005, 0.01, 0.02, 0.04, 0.08, 0.16}`. Select the smallest value satisfying:

1. final `r_eff` lies in `[d/3, d/2] = [21.3, 32]`;
2. consecutive final measurements differ by at most 5%;
3. covariance trace remains near `d`; and
4. training is finite and stable.

`select_lejepa_lambda.py` applies these checks. If no stable lambda reaches the
band, first distinguish an unequilibrated run from an optimizer instability.
Increase `M` only when a higher lambda is required but becomes unstable.

## Focused one-LR calibration

The current follow-up holds the base learning rate at `4e-4` and runs

- `lambda in {0.0125, 0.015, 0.0175}`;
- `M = 512`, `B = 128`, and projector dimension `d = 64`;
- 500 warmup steps and a cosine schedule whose horizon remains the full
  100-epoch ImageNet run; and
- a diagnostic stop/checkpoint at step 5,000.

The cosine must not be compressed into the 5,000-step cutoff.  Keeping the
full horizon makes the post-warmup LR almost constant during calibration,
prevents a near-zero LR from faking effective-rank equilibration, and makes the
step-5,000 checkpoint a resumable prefix of the final run.

The released `SlicingUnivariateTest` averages over slices.  Therefore changing
`M` does not mechanically multiply the mean SIGReg loss and we do not halve
lambda when moving from 1,024 to 512 slices.  It does change sketch noise and
the theoretical stability ceiling, so the three lambdas must be revalidated at
`M = 512` rather than inherited as already selected.

This one-LR experiment can select a provisional reference lambda.  It does not
by itself verify the manuscript's stronger claim that the equilibrium is
learning-rate independent throughout the stable LR range.

## Width transfer

For fixed batch size and projector dimension,

`lambda(n) = lambda(ref) * sqrt(n_ref / n)`.

ViT-Ti/S/B test width transfer. ViT-L also changes depth and is reported
separately as a stress test.

## Launch

```bash
bash experiments/slurm/launch_reference.sh smoke
bash experiments/slurm/launch_reference.sh workers
python experiments/analyze_lejepa_workers.py /scratch/$USER/lejepa-official-runs
bash experiments/slurm/launch_reference.sh refine
bash experiments/slurm/launch_reference.sh sweep
python experiments/select_lejepa_lambda.py /scratch/$USER/lejepa-official-runs
```

Large runs use `experiments/slurm/lejepa_gpu.sbatch` directly with an
ImageFolder containing `train/` and `val/`.

The launcher records GPU utilization every five seconds.  The `workers` mode
changes only DataLoader worker/CPU counts (4, 8, and 16), not the model, views,
loss, batch size, or optimizer.  Use its throughput and utilization measurements
to choose `WORKERS` before launching `refine`.  The analyzer selects the fewest
worker count within 2% of the best median throughput, avoiding a noisily faster
but unnecessarily CPU-heavy setting.  `refine_after_workers.sbatch` can be
submitted with an `afterok` dependency on all worker jobs to perform this
selection and launch the focused grid without an interactive session.

Each run saves a full-state `final.ckpt`, periodic step checkpoints, and
`last.ckpt` for SLURM requeue.  To continue a stopped run, pass the absolute
checkpoint through `--resume-from`, keep the same 100-epoch scheduler horizon,
and set `--max-steps` to the new total stop step (not the number of additional
steps).
