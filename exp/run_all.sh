#!/bin/bash
# exp/run_all.sh NODE [MANIFEST]
# Runs the rows of MANIFEST (default results/manifest.tsv) whose node column is NODE, in file order, one at a time.
# Each run writes results/raw/<id>.log: "## key: value" header (time, commit, load, governor, MHz, command),
# then everything the command printed, then "## exit:" and "## wall_s:".
# exit 0 -> id goes to results/done_n<NODE>.txt, and a restart skips it. Otherwise results/failed_n<NODE>.txt,
# and a restart tries it again.
# Start from the repo root, e.g.:  nohup exp/run_all.sh 1 > results/run_n1.out 2>&1 &
set -u
NODE=$1
M=${2:-results/manifest.tsv}
R=results
mkdir -p $R/raw
[ -x build/solve ] || { echo "build/solve missing; build it first (README)"; exit 1; }

exec 9> $R/lock_n$NODE                      # a second runner on the same node stops here
flock -n 9 || { echo "a runner for node $NODE is already running"; exit 1; }

DONE=$R/done_n$NODE.txt; FAILED=$R/failed_n$NODE.txt
touch $DONE $FAILED
COMMIT=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -uno)" ] || COMMIT="$COMMIT-dirty"
BIN=$(md5sum build/solve | cut -c1-12)
if [ "$NODE" = x ]; then CPU=0; else CPU=$(cut -d, -f1 /sys/devices/system/node/node$NODE/cpulist | cut -d- -f1); fi
GOV=/sys/devices/system/cpu/cpu$CPU/cpufreq/scaling_governor

TOTAL=$(awk -F'\t' -v n="$NODE" 'NR > 1 && $2 == n' "$M" | wc -l)
i=0
tail -n +2 "$M" | while IFS=$'\t' read -r id node cmd meta; do
    [ "$node" = "$NODE" ] || continue
    i=$((i + 1))
    grep -qxF "$id" $DONE && continue
    log=$R/raw/$id.log
    echo "[$i/$TOTAL] $(date '+%m-%d %H:%M:%S') $id"
    {
        echo "## id: $id"
        echo "## start: $(date -Is)"
        echo "## commit: $COMMIT"
        echo "## binary_md5: $BIN"
        echo "## host: $(hostname)"
        echo "## load: $(cut -d' ' -f1 /proc/loadavg)"
        echo "## governor: $(cat $GOV 2>/dev/null || echo na)"
        echo "## mhz: $(awk '/cpu MHz/ {s += $4; n++} END {if (n) printf "%.0f", s / n}' /proc/cpuinfo)"
        echo "## cmd: $cmd"
    } > $log
    t0=$(date +%s%N)
    timeout 21600 bash -c "$cmd" >> $log 2>&1 < /dev/null
    rc=$?
    t1=$(date +%s%N)
    echo "## exit: $rc" >> $log
    ms=$(( (t1 - t0) / 1000000 ))
    printf "## wall_s: %d.%03d\n" $((ms / 1000)) $((ms % 1000)) >> $log
    if [ $rc -eq 0 ]; then echo "$id" >> $DONE; else echo "$id" >> $FAILED; echo "    FAILED (exit $rc), see $log"; fi
done
echo "$(date '+%m-%d %H:%M:%S') finished node $NODE"
