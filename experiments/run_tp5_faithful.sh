#!/usr/bin/env bash
# Faithful TP5 / microsoft-mup width-transfer figure, adapted to LeJEPA.
# Four lr-sweep arms + one lambda*-shift mini-sweep:
#
#   arm 1  SP           : fan-in init, global lr, no calibration, lambda=16
#   arm 2  muP-classic  : spectral init + per-layer lr + calibration, lambda=4
#                         -> ablation. cor:ceiling at fixed d says its stable-lr
#                            boundary shrinks like sqrt(d/n); confirmed in the
#                            first run (0.032 -> 0.008 over 512 -> 8192 = 4x
#                            over 16x width = sqrt(16), exact).
#   arm 3  muP-full @4  : + Table-1 lambda rule, lambda(n) = 4*sqrt(256/n)
#   arm 4  muP-full @16 : same rule anchored at lambda_ref=16 (SP's lambda, and
#                         the CIFAR-100 lambda* from the proportional ladder)
#                         -> both predicted: boundary stops shrinking (~0.032
#                            at every width) and lr* aligns across widths.
#   arm 5  lam_star     : direct lambda* shift test. muP+calib, n in {1024,
#                         8192}, lambda in {1..32}, lr in {0.002, 0.008}.
#                         Prediction: lambda*(8192)/lambda*(1024)
#                         = sqrt(1024/8192) ~ 0.35 (about 1.5 grid steps).
#
# Protocol matched to mup/examples/MLP: fixed d=64 (readout analogue),
# n = 128..8192, dense log2 lr grid, full 50k images, 4000 steps (~20 epochs).
# Resumable: all 252 rows from the first two-arm run are reused untouched;
# only arms 3-5 actually train (~4 A100-hours; n=8192 rows dominate).
set -u

PY=${PY:-python}
DATASET=${DATASET:-cifar100}
# default output: keep the original filename for cifar100 so existing runs
# resume; other datasets get their own file (plot panels don't split on
# dataset, so never mix datasets in one JSON)
if [ -z "${OUT:-}" ]; then
  if [ "$DATASET" = "cifar100" ]; then OUT=tp5_faithful.json
  else OUT=tp5_faithful_${DATASET}.json; fi
fi
WIDTHS=${WIDTHS:-"128 256 512 1024 2048 4096 8192"}
# override for a finer right-arm rendering, e.g. quarter-octave near the
# boundary: LRS="... 0.008 0.0113 0.016 0.0226 0.032" (resume keeps old cells)
LRS=${LRS:-"0.0005 0.001 0.002 0.004 0.008 0.016 0.032 0.064 0.128"}
COMMON="--dataset $DATASET --dims 64 --seeds 2 --steps 4000 --n_ssl 50000 \
        --batch 256 --out $OUT"

echo "== arm 1: SP (nothing scaled; lambda=16) =="
for LR in $LRS; do
  $PY lambda_ladder.py $COMMON --widths $WIDTHS --parametrization standard \
    --lambdas 16 --lr $LR
done

echo "== arm 2: muP-classic (lambda fixed at 4; the ablation) =="
for LR in $LRS; do
  $PY lambda_ladder.py $COMMON --widths $WIDTHS --parametrization mup \
    --calibrate-scale --lambdas 4 --lr $LR
done

for REF in 4 16; do
  echo "== arm muP-full: lambda(n) = ${REF}*sqrt(256/n) =="
  for N in $WIDTHS; do
    LAM=$($PY -c "print(${REF}*(256/$N)**0.5)")
    for LR in $LRS; do
      $PY lambda_ladder.py $COMMON --widths $N --parametrization mup \
        --calibrate-scale --lambdas $LAM --lr $LR --tag lam_scaled$REF
    done
  done
done

echo "== arm 5: lambda* shift mini-sweep (muP; narrow widths test the kink) =="
# rem:optlocation predicts lambda* is width-FLAT at small n (budget-limited)
# and falls ~sqrt(1/n) once the ceiling binds; n=128/256 rows cost ~minutes.
for LR in 0.002 0.008; do
  $PY lambda_ladder.py $COMMON --widths 128 256 1024 8192 --parametrization mup \
    --calibrate-scale --lambdas 1 2 4 8 16 32 --lr $LR --tag lam_star
done

echo "== plotting =="
$PY plot_tp5.py --results $OUT --out tp5_faithful
$PY plot_tp5.py --results $OUT --out tp5_faithful_acc --metric acc_mlp

echo "Done. Send back: $OUT, tp5_faithful.png, tp5_faithful_acc.png"
