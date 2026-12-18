#!/usr/bin/env python3
"""Writes the list of every run, in the order they will run: results/manifest.tsv.

One row per run: id, node, the exact shell command, then what the run is (group, model, config, ...).
run_all.sh only executes the commands; parse.py reads the rest of the row to label the results.
Groups, in priority order (if time runs out, the first ones are done):
  main     5 small models, solved to 1e-4, delta 0 and 0.01, all configs
  big      5 big models, 200 iterations, all configs
  reorder  every ordering, 200 iterations, B1 4t and B8 4t, 8 LPs (a ratio of the same LPs; 32 would add a day)
  valid    LP 0 of each small model in each ordering, solved, then checked on the original LP
  ort      OR-Tools: the 32 LPs of main solved one by one, and 200 iterations of LP 0 of every model
  perf     perf stat counters, 200 iterations
  freq64   main again with freq=64
Every group runs rep 1 of everything, then rep 2, ..., so a slow hour hits all configs of a model alike.
A canary (the same short run every time) goes before each model block, to see how fast the server was.
"""
import argparse, os, shlex, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_ortools import params as ort_params  # the OR-Tools settings already used for the report

SMALL = "chromaticindex1024-7,ex10,graph40-40,datt256_lp,savsched1"
BIG = "a2864,L2CTA3D,thk_48,thk_63,dlr2"
CONFIGS = [  # (name, chunk, threads, par)
    ("B1_1t", 1, 1, 0), ("B1_2t", 1, 2, 0), ("B1_4t", 1, 4, 0),
    ("B8_1t", 8, 1, 0), ("B8_2t", 8, 2, 0), ("B8_4t", 8, 4, 0),
    ("B16_1t", 16, 1, 0), ("B16_2t", 16, 2, 0), ("B16_4t", 16, 4, 0),
    ("B32_1t", 32, 1, 0), ("B32_2t", 32, 2, 0), ("B32_4t", 32, 4, 0),
    ("P2x16", 16, 2, 1), ("P4x8", 8, 4, 1),  # P: batches side by side, one thread each
]
REORDER_CFGS = ["B1_4t", "B8_4t"]
PERF_CFGS = ["B1_1t", "B8_1t", "B16_1t", "B32_1t", "B8_4t", "P4x8", "B32_4t"]
ORDERINGS = ["Natural", "RCM", "RCM_row", "RCM_col", "PaToH_CN", "PaToH_CN_row", "PaToH_CN_col", "PaToH_2D",
            "PaToH_2D_row", "PaToH_2D_col"]
PERF_EVENTS = ("cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,"
               "LLC-loads,LLC-load-misses,l2_rqsts.references,l2_rqsts.miss")
NLP, DELTAS, FIXED, REORDER_NLP = 32, [0.0, 0.01], 200, 8
COLS = ["id", "node", "cmd", "group", "kind", "model", "delta", "cfg", "chunk", "threads", "par", "nlp",
        "freq", "maxit", "rep", "ord", "lp"]


def find(d, name):
    for root, _, files in os.walk(d):
        if name in files:
            return os.path.join(root, name)
    sys.exit(f"missing {name} under {d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mps-dir", required=True)
    p.add_argument("--reorder-dir", default="", help="where tools/reorder.sh wrote <model>__<ordering>.mps; empty = no reorder/valid")
    p.add_argument("--ort-exe", default=os.path.expanduser("~/pdlp_work/solvers/ortools_cpp/bin/solve"))
    p.add_argument("--small", default=SMALL)
    p.add_argument("--big", default=BIG)
    p.add_argument("--nodes", default="1", help="1, 0, 0,1 (models split over both), or x (no numactl, for testing)")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--big-reps", type=int, default=2, help="repetitions for the big models (they take most of the time)")
    p.add_argument("--perf-reps", type=int, default=1)
    p.add_argument("--groups", default="main,big,reorder,valid,ort,perf,freq64")
    p.add_argument("--quick", action="store_true", help="test: every kind of run once, 400 iterations instead of a full solve, 2 LPs for OR-Tools")
    p.add_argument("--out", default="results/manifest.tsv")
    a = p.parse_args()

    small = [m for m in a.small.split(",") if m]
    big = [m for m in a.big.split(",") if m]
    groups = a.groups.split(",")
    if not a.reorder_dir:
        groups = [g for g in groups if g not in ("reorder", "valid")]
        print("no --reorder-dir: reorder and valid left out")
    reps, big_reps, perf_reps = (1, 1, 1) if a.quick else (a.reps, a.big_reps, a.perf_reps)
    full_maxit = 400 if a.quick else 0  # 0 = solve to eps 1e-4; checks run every 200, so quick needs >= 200
    fixed = FIXED
    ort_lps = 2 if a.quick else NLP
    nodes = a.nodes.split(",")
    mps = {m: find(a.mps_dir, m + ".mps") for m in small + big}
    load, node_of = {n: 0 for n in nodes}, {}  # largest model first, to the node with the fewest bytes so far
    for m in sorted(small + big, key=lambda m: -os.path.getsize(mps[m])):
        node_of[m] = min(nodes, key=lambda n: load[n])
        load[node_of[m]] += os.path.getsize(mps[m])
    canary_model = small[0]
    rows, ncanary = [], {}

    def prefix(node, th):
        env = f"env OMP_NUM_THREADS={th} OMP_PROC_BIND=close OMP_PLACES=cores"
        return env if node == "x" else f"{env} numactl --cpunodebind={node} --membind={node}"

    def add(rid, node, cmd, **meta):
        rows.append({"id": rid, "node": node, "cmd": cmd, **{k: meta.get(k, "") for k in COLS[3:]}})

    def ours(group, m, delta, cfg, rep, maxit, freq="", ord="", file=None, nlp=NLP, perf=False, sol=""):
        name, ch, th, par = next(c for c in CONFIGS if c[0] == cfg)
        node = node_of[m]
        rid = f"{group}-{m}-{ord + '-' if ord else ''}d{delta}-{cfg}-r{rep}"
        cmd = f"{prefix(node, th)} "
        if perf:
            cmd += f"perf stat -x, -o results/raw/{rid}.perf -e {PERF_EVENTS} "
        cmd += f"build/solve many {shlex.quote(file or mps[m])} {delta} {nlp} {min(ch, nlp)}"
        cmd += " par=1" * par + (f" maxit={maxit} eps=0" if maxit else "") + (f" freq={freq}" if freq else "")
        if sol:
            cmd = f"mkdir -p {sol} && {cmd} sol={sol}"
        add(rid, node, cmd, group=group, kind="perf" if perf else "ours", model=m, delta=delta, cfg=cfg, chunk=ch,
            threads=th, par=par, nlp=nlp, freq=freq or 200, maxit=maxit, rep=rep, ord=ord)

    def canary(m):  # before each model block, on that model's node
        node = node_of[m]
        k = ncanary[node] = ncanary.get(node, 0) + 1
        add(f"canary-n{node}-{k:04d}", node,
            f"{prefix(node, 4)} build/solve many {shlex.quote(mps[canary_model])} 0 {NLP} 8 maxit={1000 if not a.quick else 200} eps=0",
            group="canary", kind="canary", model=canary_model, delta=0.0, cfg="B8_4t", chunk=8, threads=4, par=0,
            nlp=NLP, maxit=1000 if not a.quick else 200, rep=k)

    def ord_file(m, o):
        return find(a.reorder_dir, f"{m}__{o}.mps")

    # OR-Tools reads one LP per file: LP l of delta 0.01 is written once by our solver ("mps" mode)
    if "ort" in groups:
        for m in small:
            for l in range(ort_lps):
                f = f"results/lps/{m}_d0.01_lp{l}.mps"
                add(f"prep-{m}-d0.01-lp{l}", node_of[m],
                    f"mkdir -p results/lps && build/solve mps {shlex.quote(mps[m])} 0.01 {l} {f} {NLP}",
                    group="prep", kind="prep", model=m, delta=0.01, lp=l)

    for g in groups:
        if g in ("main", "freq64"):
            for rep in range(1, reps + 1):
                for m in small:
                    canary(m)
                    for d in DELTAS:
                        for c in CONFIGS:
                            ours(g, m, d, c[0], rep, full_maxit, freq=64 if g == "freq64" else "")
        elif g == "big":
            for rep in range(1, big_reps + 1):
                for m in big:
                    canary(m)
                    for c in CONFIGS:
                        ours(g, m, 0.0, c[0], rep, fixed)
        elif g == "reorder":
            for rep in range(1, max(reps, big_reps) + 1):
                for m in [m for m in small if rep <= reps] + [m for m in big if rep <= big_reps]:
                    canary(m)
                    for c in REORDER_CFGS:
                        for o in ORDERINGS:
                            ours(g, m, 0.0, c, rep, fixed, ord=o, file=ord_file(m, o), nlp=REORDER_NLP)
        elif g == "valid":  # LP 0 has the original c, so it is the same LP in every ordering
            for m in small:
                for o in ORDERINGS:
                    ours(g, m, 0.0, "B1_4t", 1, 0, ord=o, file=ord_file(m, o), nlp=1,
                         sol=f"results/sol/valid-{m}-{o}")
                for o in ORDERINGS:
                    cmd = (f"python3 exp/check_reorder.py {shlex.quote(mps[m])} {shlex.quote(ord_file(m, o))} "
                           f"results/sol/valid-{m}-{o}/b0.sol results/sol/valid-{m}-Natural/b0.sol")
                    add(f"check-{m}-{o}", node_of[m], cmd, group="valid", kind="check", model=m, ord=o)
        elif g == "ort":
            for rep in range(1, reps + 1):
                for m in small:
                    canary(m)
                    for d in DELTAS:
                        for th in (1, 2, 4):
                            for l in range(ort_lps):
                                f = mps[m] if d == 0 else f"results/lps/{m}_d0.01_lp{l}.mps"
                                prm = ort_params(full_maxit, th, "default")
                                cmd = (f"{prefix(node_of[m], th)} {shlex.quote(a.ort_exe)} --input {shlex.quote(f)} "
                                       f"--solver pdlp --num_threads {th} --params {shlex.quote(prm)}")
                                add(f"ort-{m}-d{d}-{th}t-lp{l}-r{rep}", node_of[m], cmd, group="ort", kind="ort",
                                    model=m, delta=d, cfg=f"ORT_{th}t", threads=th, nlp=1, maxit=full_maxit,
                                    rep=rep, lp=l)
            for rep in range(1, big_reps + 1):  # cost of one iteration, LP 0, all models
                for m in small + big:
                    canary(m)
                    for th in (1, 2, 4):
                        prm = ort_params(fixed, th)
                        cmd = (f"{prefix(node_of[m], th)} {shlex.quote(a.ort_exe)} --input {shlex.quote(mps[m])} "
                               f"--solver pdlp --num_threads {th} --params {shlex.quote(prm)}")
                        add(f"ortfix-{m}-{th}t-r{rep}", node_of[m], cmd, group="ortfix", kind="ort", model=m,
                            delta=0.0, cfg=f"ORT_{th}t", threads=th, nlp=1, maxit=fixed, rep=rep, lp=0)
        elif g == "perf":
            for rep in range(1, perf_reps + 1):
                for m in small + big:
                    canary(m)
                    for c in PERF_CFGS:
                        ours(g, m, 0.0, c, rep, fixed, perf=True)
        else:
            sys.exit(f"unknown group {g}")

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate ids")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\t".join(COLS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in COLS) + "\n")
    count = {}
    for r in rows:
        key = (r["node"], r["group"])
        count[key] = count.get(key, 0) + 1
    print(f"{a.out}: {len(rows)} runs; models per node: " +
          ", ".join(f"{n}: {' '.join(m for m in node_of if node_of[m] == n)}" for n in nodes))
    for (node, g), n in sorted(count.items()):
        print(f"  node {node} {g:8s} {n}")


if __name__ == "__main__":
    main()
