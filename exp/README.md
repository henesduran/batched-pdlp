# exp: the measurement pipeline

Four steps, each one file. Run everything from the repo root.

```
exp/make_manifest.py   list every run, in order          -> results/manifest.tsv
exp/run_all.sh         run the list, one run at a time    -> results/raw/<id>.log
exp/parse.py           read every log                     -> results/all_runs.csv, all_lps.csv, anomalies.csv
exp/make_tables.py     medians and tables                 -> results/cells.csv, results/tables/*.md
```
`exp/check_reorder.py` is called by the manifest itself: it checks a solution of a reordered LP on the original LP.

## Rules

- Nothing runs that is not in the manifest. To add a run, change make_manifest.py and write the manifest again.
- One runner per node, enforced by a lock. Runs never overlap on a node.
- Each log starts with when, which commit, which binary, the load, governor and MHz, and the exact command.
- Raw logs are never edited. parse.py and make_tables.py can be rerun at any time, also while runs go on.
- Every time in the tables is for all 32 LPs, except reorder: 8 LPs, shown as ratios to Natural. Medians over repetitions; spread is shown next to them.
- A canary (the same 1000-iteration run) goes before each model block. A run after a canary more than 10%
  slower than that node's median canary is flagged and left out of the medians (it stays in all_runs.csv).

## Steps on dolap

```
git pull && git log -1                                 # the commit the logs will name
mkdir -p build && g++ -O3 -march=native -fopenmp -std=c++17 -Isrc bench/solve.cpp src/mps.cpp -o build/solve
python3 exp/make_manifest.py --mps-dir MODELS --reorder-dir REORDER --quick --small chromaticindex1024-7 --big a2864
nohup exp/run_all.sh 1 > results/run_n1.out 2>&1 &     # quick test: every kind of run once
python3 exp/parse.py && python3 exp/make_tables.py && cat results/anomalies.csv
```
If the quick test is clean: `mv results results_quick`, write the real manifest (same command without
`--quick --small --big`, plus `--nodes 1` or `--nodes 0,1`) and start one runner per node.
A stopped runner is restarted with the same command; it skips what is in results/done_n<NODE>.txt.

## Options of make_manifest.py

`--reps` (3), `--big-reps` (2, the big models take most of the time), `--perf-reps` (1),
`--groups main,big,reorder,valid,ort,perf,freq64` (priority order), `--nodes 1 | 0 | 0,1`.
