#!/bin/bash
# gpu/sweep.sh MPS_DIR OUT_DIR [REPS=3] [NLP=256]
# For every MPS_DIR/*.mps, REPS times:
#   solve   NLP LPs, delta 0.01, solved to 1e-4, batch 1 .. NLP   (not for __RCM files: their LPs are perturbed differently)
#   fixed   64 copies of the LP, 400 iterations, batch 1, 16, 64  (for comparing <model> with <model>__RCM)
# Odd repetitions go through the batch sizes upwards, even ones downwards, so a GPU that warms up does not favour one end.
# Finished runs are skipped on a restart. Then: python3 gpu/table.py OUT_DIR
set -eu
DIR=$1; OUT=$2; REPS=${3:-3}; NLP=${4:-256}
mkdir -p "$OUT"
UP=1; for b in 8 16 32 64 128 256 512; do [ $b -le "$NLP" ] && UP=$UP,$b; done
DOWN=$(echo "$UP" | tr , '\n' | tac | paste -sd,)
run() {  # run LOG args...
    local log=$1; shift
    [ -f "$log" ] && return
    echo "$(date +%H:%M:%S) $log"
    build/solve_gpu "$@" > "$log.tmp" 2>&1 || { echo "FAILED, see $log.tmp"; return; }
    mv "$log.tmp" "$log"
}
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > "$OUT/gpu.txt"
for r in $(seq "$REPS"); do
    if [ $((r % 2)) = 1 ]; then L=$UP; F=1,16,64; else L=$DOWN; F=64,16,1; fi
    for f in "$DIR"/*.mps; do
        m=$(basename "$f" .mps)
        run "$OUT/fixed-$m-r$r.log" "$f" 0 64 $F maxit=400 eps=0
        case $m in *__RCM) ;; *) run "$OUT/solve-$m-r$r.log" "$f" 0.01 "$NLP" "$L" ;; esac
    done
done
echo "sweep finished"
