#!/usr/bin/env python3
"""Reads results/all_runs.csv (parse.py) and writes results/cells.csv and results/tables/*.md.

cells.csv: one row per measured cell (group, model, delta, cfg, ordering, freq) over its repetitions:
  median, min, max, spread = (max - min) / median, speedup vs B1_1t and vs B8_1t of the same cell row.
  For OR-Tools a repetition is the sum of the solve times of its 32 LPs, so it is comparable to our 32-LP time.
Every time is the total for all 32 LPs. Flagged runs are left out (see anomalies.csv), and counted in n_flagged.
The .md tables are only views of cells.csv; any other comparison is a filter on cells.csv or all_runs.csv.
"""
import csv, os, statistics
from collections import defaultdict

R = "results"
T = f"{R}/tables"
CFGS = ["B1_1t", "B1_2t", "B1_4t", "B8_1t", "B8_2t", "B8_4t", "B16_1t", "B16_2t", "B16_4t", "B32_1t", "B32_2t",
        "B32_4t", "P2x16", "P4x8", "ORT_1t", "ORT_2t", "ORT_4t"]
ORDS = ["Natural", "RCM", "RCM_row", "RCM_col", "PaToH_CN", "PaToH_CN_row", "PaToH_CN_col", "PaToH_2D",
            "PaToH_2D_row", "PaToH_2D_col"]


def threads(cfg):  # B8_4t -> 4, P4x8 -> 4, P2x16 -> 2
    return int(cfg[1]) if cfg.startswith("P") else int(cfg.split("_")[1][:-1])


def f(x):
    return float(x) if x not in ("", None) else None


def main():
    runs = list(csv.DictReader(open(f"{R}/all_runs.csv")))
    reps, flagged, extra = defaultdict(lambda: defaultdict(float)), defaultdict(int), defaultdict(list)
    for r in runs:
        if r["kind"] not in ("ours", "ort", "perf"):
            continue
        key = (r["group"], r["model"], r["delta"], r["cfg"], r["ord"], r["freq"])
        if r["flag"] or f(r.get("time_s")) is None:
            flagged[key] += 1
            continue
        reps[key][r["rep"]] += f(r["time_s"])  # OR-Tools: one run per LP, summed per repetition
        if r["kind"] == "ours" and f(r["total_lp_iters"]):  # cost of one LP iteration without setup
            extra[key].append((f(r["time_s"]) - f(r["setup_s"])) / f(r["total_lp_iters"]) * 1000)
        elif f(r.get("ms_per_iter")) is not None:
            extra[key].append(f(r["ms_per_iter"]))
    cells = {}
    for key, v in reps.items():
        t = list(v.values())
        med = statistics.median(t)
        cells[key] = {"group": key[0], "model": key[1], "delta": key[2], "cfg": key[3], "ord": key[4],
                      "freq": key[5], "n": len(t), "n_flagged": flagged.get(key, 0), "median_s": round(med, 3),
                      "min_s": round(min(t), 3), "max_s": round(max(t), 3),
                      "spread_pct": round(100 * (max(t) - min(t)) / med, 1) if med else "",
                      "ms_per_iter": round(statistics.median(extra[key]), 4) if extra[key] else ""}
    for key, c in cells.items():
        for base in ("B1_1t", "B8_1t"):
            b = cells.get(key[:3] + (base,) + key[4:])
            c[f"speedup_vs_{base}"] = round(b["median_s"] / c["median_s"], 2) if b and c["median_s"] else ""
    rows = sorted(cells.values(), key=lambda c: (c["group"], c["model"], c["delta"], c["ord"], c["freq"],
                                                 CFGS.index(c["cfg"]) if c["cfg"] in CFGS else 99))
    if not rows:
        print("no finished timing runs yet")
        return
    os.makedirs(T, exist_ok=True)
    with open(f"{R}/cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def get(g, m, d, cfg, o="", fr=None):
        for c in rows:
            if (c["group"], c["model"], c["delta"], c["cfg"], c["ord"]) == (g, m, d, cfg, o) and (fr is None or c["freq"] == fr):
                return c

    def table(name, title, head, body):
        with open(f"{T}/{name}.md", "w") as fh:
            fh.write(f"# {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
            for b in body:
                fh.write("| " + " | ".join(str(x) for x in b) + " |\n")

    def keys(g):
        return sorted({(c["model"], c["delta"]) for c in rows if c["group"] == g})

    for g in ("main", "big", "freq64"):
        cfgs = [x for x in CFGS if any(c["group"] == g and c["cfg"] == x for c in rows)]
        if not cfgs:
            continue
        for val, label in (("median_s", "seconds for 32 LPs (median)"), ("speedup_vs_B1_1t", "speedup vs B1 1 thread"),
                           ("speedup_vs_B8_1t", "speedup vs B8 1 thread"), ("spread_pct", "spread over repetitions, %")):
            body = [[m, d] + [(get(g, m, d, x) or {}).get(val, "") for x in cfgs] for m, d in keys(g)]
            table(f"{g}_{val}", f"{g}: {label}", ["model", "delta"] + cfgs, body)

    def ratio(a, b):
        return round(a["median_s"] / b["median_s"], 2) if a and b and b["median_s"] else ""

    body = []  # reordering: natural time / ordered time, 200 iterations
    for m, d in keys("reorder"):
        for cfg in ("B1_4t", "B8_4t"):
            nat = get("reorder", m, d, cfg, "Natural")
            if nat:
                body.append([m, cfg, nat["median_s"]] + [ratio(nat, get("reorder", m, d, cfg, o)) for o in ORDS[1:]])
    if body:
        table("reorder", "reordering, 8 LPs, 200 iterations: Natural seconds, then Natural / ordered (> 1 = faster)",
              ["model", "cfg", "Natural s"] + ORDS[1:], body)

    body = []  # OR-Tools vs our best, 32 LPs solved, same thread count
    for m, d in keys("ort"):
        for th in (1, 2, 4):
            o = get("ort", m, d, f"ORT_{th}t")
            ours = [c for c in rows if c["group"] == "main" and (c["model"], c["delta"]) == (m, d)
                    and threads(c["cfg"]) == th]
            best = min(ours, key=lambda c: c["median_s"]) if ours else None
            if o:
                body.append([m, d, th, o["median_s"], best["cfg"] if best else "", best["median_s"] if best else "",
                             round(o["median_s"] / best["median_s"], 2) if best else ""])
    if body:
        table("ortools", "OR-Tools vs our best config with the same threads (32 LPs, solved)",
              ["model", "delta", "threads", "OR-Tools s", "our best", "our s", "OR-Tools / ours"], body)

    body = []  # one iteration, no batching: OR-Tools vs B1, 200 iterations
    for m, d in keys("ortfix"):
        for th in (1, 2, 4):
            o, b = get("ortfix", m, d, f"ORT_{th}t"), get("big", m, d, f"B1_{th}t") or get("main", m, d, f"B1_{th}t", fr="200")
            if o:
                body.append([m, th, o["ms_per_iter"], b["ms_per_iter"] if b else "",
                             round(o["ms_per_iter"] / b["ms_per_iter"], 2) if b and b["ms_per_iter"] else ""])
    if body:
        table("ortfix", "ms per iteration of one LP: OR-Tools (200 iterations) vs our B1 (big: 200 iterations, small: full solve), setup excluded",
              ["model", "threads", "OR-Tools ms", "B1 ms", "ratio"], body)

    body = []  # perf counters
    for r in runs:
        if r["kind"] == "perf" and "counters not read" not in r["flag"]:  # counts do not depend on server speed
            g = lambda k: f(r.get("perf_" + k))
            ratio = lambda a, b: round(g(a) / g(b), 4) if g(a) is not None and g(b) else ""
            body.append([r["model"], r["cfg"], r["rep"], ratio("instructions", "cycles"),
                         ratio("l2_rqsts_miss", "l2_rqsts_references"), ratio("LLC_load_misses", "LLC_loads"),
                         r.get("perf_l2_rqsts_miss", ""), r.get("perf_LLC_load_misses", "")])
    if body:
        table("perf", "hardware counters: IPC, miss ratios and miss counts (all threads)",
              ["model", "cfg", "rep", "IPC", "L2 miss ratio", "LLC miss ratio", "L2 misses", "LLC misses"], body)

    body = [[r["model"], r["ord"], r.get("kkt_ok", ""), r.get("kkt_rp", ""), r.get("kkt_rd", ""), r.get("kkt_gap", ""),
             r.get("kkt_pobj", ""), r.get("max_rel_dx_vs_natural", "")] for r in runs if r["kind"] == "check"]
    if body:
        table("valid", "reordered solutions checked on the original LP (LP 0, eps 1e-4)",
              ["model", "ordering", "KKT ok", "rel primal", "rel dual", "gap", "objective", "max rel |x - x_Natural|"], body)
    print(f"{len(rows)} cells in {R}/cells.csv, tables in {T}/")


if __name__ == "__main__":
    main()
