#!/usr/bin/env bash
# Full experiment portfolio for the muP-JEPA paper (P1-P4).
# Every invocation is resumable (full-config resume keys), so this script can
# be interrupted and rerun freely; finished configs are skipped.
#
# Estimated total on an A100: ~5-7 hours.
# Usage:  bash run_all_arms.sh            (or sbatch a wrapper around it)
#         ADAM_LR=1e-2 bash run_all_arms.sh   to override the Adam base lr
set -u

PY=${PY:-python}
COMMON="--dataset cifar100 --calibrate-scale"
ADAM_LR=${ADAM_LR:-3e-3}

echo "=============================================================="
echo "P1: TP5-style lr x width sweep, muP vs standard (~1-2 h)"
echo "    -> lr_transfer.json ; readout: optimal base lr flat under"
echo "       muP, drifting under standard"
echo "=============================================================="
for P in mup standard; do
  for LR in 0.03 0.1 0.3 1 3 10; do
    $PY lambda_ladder.py $COMMON --parametrization $P --lr $LR \
      --lambdas 4 --dims 32 64 128 256 512 --seeds 3 --out lr_transfer.json
  done
done

echo "=============================================================="
echo "P2a: extended proportional ladder, fine lambda grid (~2 h)"
echo "    -> drift.json ; readout: is the d=256 softening of lambda*"
echo "       a real slow drift or a finite-size effect?"
echo "=============================================================="
$PY lambda_ladder.py $COMMON --lr 0.3 \
  --lambdas 0.5 0.7 1 1.4 2 2.8 4 5.7 --dims 256 512 1024 --seeds 5 \
  --out drift.json

echo "=============================================================="
echo "P2b: budget probe at d=512, 4x training length (~1 h)"
echo "    -> drift.json ; readout: does lambda* move with T?"
echo "       (moves => budget-limited; static => ceiling-limited)"
echo "=============================================================="
$PY lambda_ladder.py $COMMON --lr 0.3 --steps 10000 \
  --lambdas 0.5 0.7 1 1.4 2 2.8 4 5.7 --dims 512 --seeds 3 \
  --out drift.json

echo "=============================================================="
echo "P3: fixed-backbone sqrt(d) control, n=2048 (~1 h)"
echo "    -> fixedn.json ; readout: lambda* rising ~2x per 4x in d"
echo "       (the positive control for the flat proportional result)"
echo "=============================================================="
$PY lambda_ladder.py $COMMON --lr 0.3 --fixed-n 2048 \
  --dims 32 128 512 --lambdas 1 2 4 8 16 32 --seeds 5 --out fixedn.json

echo "=============================================================="
echo "P4a: Adam base-lr scan (minutes)"
echo "    -> adam_scan.json ; pick the lr with trace/d ~ 1 and best"
echo "       acc, then rerun with ADAM_LR=<best> if != ${ADAM_LR}"
echo "=============================================================="
for LR in 1e-3 3e-3 1e-2 3e-2; do
  $PY lambda_ladder.py $COMMON --optimizer adamw --lr $LR \
    --lambdas 4 --dims 64 --seeds 1 --out adam_scan.json
done

echo "=============================================================="
echo "P4b: Adam lambda ladder at base lr ${ADAM_LR} (~1 h)"
echo "    -> adam.json ; readout: does flat lambda* + trace-matching"
echo "       survive the optimizer people actually use? (rem:adam)"
echo "=============================================================="
$PY lambda_ladder.py $COMMON --optimizer adamw --lr $ADAM_LR \
  --lambdas 0.25 1 4 16 64 --dims 32 64 128 256 512 --seeds 5 --out adam.json

echo "=============================================================="
echo "All arms done. Send back: lr_transfer.json drift.json"
echo "fixedn.json adam_scan.json adam.json"
echo "=============================================================="
