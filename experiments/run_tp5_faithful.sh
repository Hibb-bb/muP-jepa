#!/usr/bin/env bash
# Faithful reproduction of the TP5 / microsoft-mup MLP width-transfer figure,
# adapted to LeJEPA. Protocol matched to mup/examples/MLP/main.py:
#
#   - FIXED embedding d=64 (the analogue of their fixed 10-class readout;
#     this is the layer whose drift the SP panel is supposed to expose --
#     our earlier proportional-width run co-scaled it away)
#   - backbone width ladder n = 128 ... 8192 (64x; theirs was 64..8192)
#   - dense log2-spaced lr grid (9 points, 2^-11 .. 2^-3)
#   - LONGER training: full 50k images, 4000 steps @ batch 256 (~20 epochs,
#     matching their 20 epochs)
#   - muP arm: spectral init + per-layer lr + trace calibration, lambda=4
#   - SP arm:  fan-in init, global lr, NO calibration (a true SP baseline),
#     lambda=16 (its own trace-matched value)
#
# Resumable: interrupt and rerun freely. ~4-6 A100-hours (n=8192 dominates;
# drop it from WIDTHS to halve the cost).
set -u

PY=${PY:-python}
OUT=${OUT:-tp5_faithful.json}
WIDTHS=${WIDTHS:-"128 256 512 1024 2048 4096 8192"}
LRS="0.0005 0.001 0.002 0.004 0.008 0.016 0.032 0.064 0.128"
COMMON="--dataset cifar100 --dims 64 --widths $WIDTHS --seeds 2 \
        --steps 4000 --n_ssl 50000 --batch 256 --out $OUT"

echo "== muP arm (spectral init, per-layer lr, calibrated, lambda=4) =="
for LR in $LRS; do
  $PY lambda_ladder.py $COMMON --parametrization mup --calibrate-scale \
    --lambdas 4 --lr $LR
done

echo "== SP arm (fan-in init, global lr, NO calibration, lambda=16) =="
for LR in $LRS; do
  $PY lambda_ladder.py $COMMON --parametrization standard \
    --lambdas 16 --lr $LR
done

echo "== plotting =="
$PY plot_tp5.py --results $OUT --out tp5_faithful
$PY plot_tp5.py --results $OUT --out tp5_faithful_acc --metric acc_lin

echo "Done. Send back: $OUT, tp5_faithful.png, tp5_faithful_acc.png"
