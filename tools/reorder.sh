#!/bin/sh
# tools/reorder.sh SPARSEVIZ model.mps OUTDIR ["Natural RCM ..."]
# SparseViz orders the bipartite graph [0 A; A^T 0] of the model; sv.py writes the same LP with rows and
# columns in that order to OUTDIR/<model>__<ordering>.mps. Natural keeps the order (same writer, for comparison).
SV=$(readlink -f "$1"); F=$2; ORDS=${4:-"Natural RCM AMD Gray DegSort SlashBurn"}
mkdir -p "$3" && D=$(cd "$3" && pwd)
M=$(basename "$F" .mps); T=$(dirname "$0")
mkdir -p $D/mtx $D/ord $D/viz $D/log
[ -s $D/mtx/$M.mtx ] || python3 $T/sv.py bip "$F" $D/mtx/$M.mtx
for o in $ORDS; do
  c=$o; [ $o = DegSort ] && c=DynaDeg
  cat > $D/log/${o}_$M.config <<END
*LICENCES*
RABBIT_LICENCE = None
*SETTINGS*
LOG_FILE = log.csv
TIMING_LOG = TRUE
PROJECT_DIR = $D/
MATRIX_FILES_DIR = $D/mtx/
MATRIX_ORDERING_FILES_DIR = $D/ord/
MATRIX_VISUALIZATION_FILES_DIR = $D/viz/
EXPORT_ORDERED_SPARSE_STRUCTURES = FALSE
USE_EXISTING_ORDERED_SPARSE_STRUCTURES = FALSE
EXPORT_ORDERINGS = TRUE
USE_EXISTING_ORDERINGS = FALSE
ZOO_TYPE = MAT
CHART_TYPE = NNZ
MAX_DIM = 64
*MATRICES*
$M.mtx
*MATRIX_ORDERINGS*
$c | $o
END
  (cd $D/viz && OMP_NUM_THREADS=1 timeout 3600 "$SV" $D/log/${o}_$M.config > $D/log/${o}_$M.txt 2>&1)
  if [ -s $D/ord/${o}_$M.bin ]; then
    python3 $T/sv.py reorder "$F" $D/ord/${o}_$M.bin $D/${M}__$o.mps
  else
    echo "$M $o: no ordering written, see $D/log/${o}_$M.txt"
  fi
done
