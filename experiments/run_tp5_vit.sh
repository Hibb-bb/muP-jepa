#!/usr/bin/env bash
# TP5-style width-transfer figure on a TRANSFORMER (pre-LN ViT-lite), the
# analogue of mup/examples/Transformer (their Figure 1) for LeJEPA, with
# AdamW per Table 1's Adam column.
#
# Same four lr-sweep arms as run_tp5_faithful.sh plus the lambda* mini-sweep:
#   arm 1  SP           : fan-in init, 1/sqrt(d_head) attention, global lr,
#                         no calibration, lambda=16
#   arm 2  muP-classic  : spectral init + per-layer lr (256/fan_in) +
#                         1/d_head attention + zero-init queries +
#                         calibration, lambda FIXED at 4
#   arm 3  muP-full @4  : + lambda(n) = 4*sqrt(256/n)
#   arm 4  muP-full @16 : + lambda(n) = 16*sqrt(256/n)
#   arm 5  lam_star     : lambda in {1..32} at n in {128, 1024} (kink test,
#                         rem:optlocation -- under LayerNorm the prediction
#                         is budget-limited lambda*, i.e. width-FLAT)
#
# ViT: 4x4 patches on the 28x28 crops (49 tokens), depth 4, nhead=4 fixed so
# d_head = n/4 grows with width (as in mup's example; hence the 1/d_head rule).
# n = 128..1024 by default; add 2048 if you have the hours (quadratic cost).
# Theory notes for this arm: LayerNorm removes the radial (trace) channel, so
# rem:optlocation predicts NO scale-collapse floor and a budget-limited
# (width-flat) lambda*; the eta-optimum should still transfer under arm 3/4.
# Resumable; ~6-8 A100-hours at default widths.
set -u

PY=${PY:-python}
DATASET=${DATASET:-cifar100}
if [ -z "${OUT:-}" ]; then OUT=tp5_vit_${DATASET}.json; fi
WIDTHS=${WIDTHS:-"128 256 512 1024"}
# AdamW grid (base lr = lr of a fan_in-256 layer); extend left if no U yet
LRS=${LRS:-"0.000125 0.00025 0.0005 0.001 0.002 0.004 0.008 0.016"}
COMMON="--arch vit --optimizer adamw --dataset $DATASET --dims 64 --seeds 2 \
        --steps 4000 --n_ssl 50000 --batch 256 --out $OUT"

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

echo "== arm 5: lambda* shift mini-sweep (kink / LayerNorm-floor test) =="
for LR in 0.001 0.004; do
  $PY lambda_ladder.py $COMMON --widths 128 1024 --parametrization mup \
    --calibrate-scale --lambdas 1 2 4 8 16 32 --lr $LR --tag lam_star
done

echo "== plotting =="
$PY plot_tp5.py --results $OUT --out tp5_vit
$PY plot_tp5.py --results $OUT --out tp5_vit_paper --style paper --exclude-tags lam_scaled16
$PY plot_tp5.py --results $OUT --out tp5_vit_acc --metric acc_lin

echo "Done. Send back: $OUT, tp5_vit.png, tp5_vit_paper.png, tp5_vit_acc.png"
