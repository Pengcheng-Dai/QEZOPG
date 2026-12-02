#!/usr/bin/env bash
# All algorithms x 10 seeds (0, 10, ..., 90). CPU use ~ PARALLEL_RUNS * WORKERS cores.
set -e
CONFIG=configs/default.yaml
TAG=main
ALGOS="TF TF-K BF SF"
SEEDS="0 10 20 30 40 50 60 70 80 90"
WORKERS=4
PARALLEL_RUNS=8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p logs
for algo in $ALGOS; do
  for seed in $SEEDS; do
    echo "python run.py --algo $algo --seed $seed --config $CONFIG --tag $TAG --workers $WORKERS > logs/${TAG}_${algo}_${seed}.log 2>&1"
  done
done | xargs -P "$PARALLEL_RUNS" -I CMD bash -c CMD

python plot.py --tag "$TAG" --metric eval --smooth 5
python plot.py --tag "$TAG" --metric greedy --smooth 5
