#!/bin/sh
# tools/reorder.sh SPARSEVIZ model.mps OUTDIR
# Writes OUTDIR/<model>__<ordering>.mps: the same LP with rows and columns in the order of each ordering.
#   Natural: original order, rewritten by the same script (the baseline)
#   RCM: SparseViz's RCM on the bipartite graph [0 A; A^T 0]
#   PaToH_CN PaToH_2D: SparseViz's PaToH ordering on A itself (column-net, 2D model)
#   (no PaToH_RN: SparseViz's PatohOrdering.cpp loops to m instead of n there and crashes when m > n)
#   <ordering>: rows and columns reordered; <ordering>_row: only the rows; <ordering>_col: only the columns
SV=$(readlink -f "$1"); F=$2
mkdir -p "$3" && D=$(cd "$3" && pwd)
M=$(basename "$F" .mps); T=$(dirname "$0")
mkdir -p $D/mtx $D/ord $D/viz $D/log
[ -s $D/mtx/${M}_bip.mtx ] || python3 $T/sv.py bip "$F" $D/mtx/${M}_bip.mtx
[ -s $D/mtx/$M.mtx ] || python3 $T/sv.py mtx "$F" $D/mtx/$M.mtx

run() {  # run MATRIX "CLASS | NAME [| PARAMS]" NAME
  cat > $D/log/$3_$M.config <<END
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
$1.mtx
*MATRIX_ORDERINGS*
$2
END
  (cd $D/viz && OMP_NUM_THREADS=1 timeout 3600 "$SV" $D/log/$3_$M.config > $D/log/$3_$M.txt 2>&1)
  [ -s $D/ord/$3_$1.bin ] || echo "$M $3: no ordering written, see $D/log/$3_$M.txt"
}
write() {  # write NAME BIN [rows|cols]
  [ -s "$2" ] && python3 $T/sv.py reorder "$F" "$2" $D/${M}__$1.mps $3
}

run ${M}_bip "Natural | Natural" Natural && write Natural $D/ord/Natural_${M}_bip.bin
run ${M}_bip "RCM | RCM" RCM
write RCM $D/ord/RCM_${M}_bip.bin; write RCM_row $D/ord/RCM_${M}_bip.bin rows; write RCM_col $D/ord/RCM_${M}_bip.bin cols
for p in CN 2D; do
  run $M "Patoh | PaToH_$p | 64/$p/UNIT/CON/END/RCM" PaToH_$p
  write PaToH_$p $D/ord/PaToH_${p}_$M.bin; write PaToH_${p}_row $D/ord/PaToH_${p}_$M.bin rows
  write PaToH_${p}_col $D/ord/PaToH_${p}_$M.bin cols
done
