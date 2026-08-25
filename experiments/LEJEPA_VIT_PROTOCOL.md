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
- `M = 1024` random slices and 17 quadrature points
- AdamW, bf16, one-epoch linear warmup, then cosine decay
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

## Width transfer

For fixed batch size and projector dimension,

`lambda(n) = lambda(ref) * sqrt(n_ref / n)`.

ViT-Ti/S/B test width transfer. ViT-L also changes depth and is reported
separately as a stress test.

## Launch

```bash
bash experiments/slurm/launch_reference.sh smoke
bash experiments/slurm/launch_reference.sh sweep
python experiments/select_lejepa_lambda.py /scratch/$USER/lejepa-official-runs
```

Large runs use `experiments/slurm/lejepa_gpu.sbatch` directly with an
ImageFolder containing `train/` and `val/`.
