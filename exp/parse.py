#!/usr/bin/env python3
"""Reads results/manifest.tsv and every results/raw/<id>.log, writes:
  results/all_runs.csv   one row per run: what it was (from the manifest), the log header, every number it printed
  results/all_lps.csv    one row per LP of every run of our solver and of OR-Tools
  results/anomalies.csv  runs to look at, with the reason
Runs not started yet are left out. Raw logs are never changed, so this can be rerun at any time.
"""
import csv, os, re, statistics, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_ortools import parse as ort_parse  # the OR-Tools log reader already used for the report

R = "results"
OURS_LP = re.compile(r"^[^,#]+,[^,]+,\d+,\d+,\d+,(OPTIMAL|MAXITER),")
NUMS = {"time_s": r"# time total ([\d.]+) s", "total_lp_iters": r"total_lp_iters (\d+)",
        "ms_per_lp_iter": r"per LP-iter ([\d.]+) ms", "setup_s": r"setup ([\d.]+) s",
        "spmm_main_s": r"spmm_main ([\d.]+) s", "spmm_check_s": r"spmm_check ([\d.]+) s",
        "check_other_s": r"check_other ([\d.]+) s", "other_s": r" other ([\d.]+) s"}


def ours(text, row, lps):
    for k, rx in NUMS.items():
        m = re.search(rx, text)
        row[k] = float(m.group(1)) if m else ""
    n = {"OPTIMAL": 0, "MAXITER": 0}
    worst = {"rp": 0.0, "rd": 0.0, "gap": 0.0}
    for line in text.splitlines():
        if OURS_LP.match(line):  # matrix,delta,nlp,chunk,lp,status,iters,pobj,dobj,rp,rd,gap
            p = line.split(",")
            n[p[5]] += 1
            lp = {"lp": int(p[4]), "status": p[5], "iters": int(p[6]), "pobj": p[7], "dobj": p[8],
                  "rp": float(p[9]), "rd": float(p[10]), "gap": float(p[11])}
            for k in worst:
                worst[k] = max(worst[k], lp[k])
            lps.append(lp)
    row["n_optimal"], row["n_maxiter"] = n["OPTIMAL"], n["MAXITER"]
    row.update({f"max_{k}": v for k, v in worst.items()})


def ort(text, row, lps):
    d = ort_parse(text)
    row["ort_termination"] = d["term"]
    row["ort_wall_s"] = "" if d["wall"] is None else d["wall"]
    if d["final"] and d["first"]:
        it, tf, rp, rd, gap, po, do = d["final"]
        it, tf, t0 = int(it), float(tf), float(d["first"][1])
        row.update({"iters": it, "ort_t_iter0_s": t0, "ort_t_final_s": tf, "time_s": tf,
                    "ms_per_iter": round((tf - t0) / it * 1000, 4) if it else ""})
        lps.append({"lp": row["lp"], "status": d["term"], "iters": it, "pobj": po, "dobj": do,
                    "rp": float(rp), "rd": float(rd), "gap": float(gap)})


def perf(path, row):  # perf stat -x, form: value,unit,event,run_time,pct,... (written by src/perf.hpp)
    if not os.path.exists(path):
        return
    for line in open(path):
        p = line.strip().split(",")
        if len(p) > 2 and not line.startswith("#"):
            row["perf_" + p[2].replace("-", "_").replace(".", "_")] = p[0]


def main():
    man = list(csv.DictReader(open(f"{R}/manifest.tsv"), delimiter="\t"))
    runs, lps_all, bad = [], [], []
    for m in man:
        log = f"{R}/raw/{m['id']}.log"
        if not os.path.exists(log):
            continue
        text = open(log, errors="replace").read()
        row = {k: v for k, v in m.items() if k != "cmd"}
        for k, v in re.findall(r"^## (\w+): (.*)$", text, re.M):
            if k not in ("id", "cmd"):
                row[k] = v.strip()
        lps = []
        if m["kind"] in ("ours", "perf", "canary"):
            ours(text, row, lps)
        if m["kind"] == "perf":
            perf(f"{R}/raw/{m['id']}.perf", row)
        if m["kind"] == "ort":
            ort(text, row, lps)
        for lp in lps:
            lps_all.append({**{k: m[k] for k in ("id", "group", "kind", "model", "delta", "cfg", "freq", "maxit", "rep",
                                              "ord")}, **lp})
        why = []
        if "exit" not in row:
            why.append("running or killed")
        elif row["exit"] != "0":
            why.append(f"exit {row['exit']}")
        if m["kind"] in ("ours", "perf", "canary") and row.get("time_s") == "" and "exit" in row:
            why.append("no time line")
        if m["kind"] in ("ours", "perf") and m["maxit"] == "0" and row.get("n_optimal") != int(m["nlp"]):
            why.append(f"{row.get('n_optimal')}/{m['nlp']} optimal")
        if m["kind"] == "ort" and m["maxit"] == "0" and "OPTIMAL" not in row.get("ort_termination", ""):
            why.append(f"OR-Tools {row.get('ort_termination')}")
        if m["kind"] == "perf" and "exit" in row and not row.get("perf_cycles"):
            why.append("hardware counters not read (see the .perf file)")
        if m["kind"] == "check" and row.get("kkt_ok") != "1":
            why.append("solution fails the KKT check on the original LP")
        row["flag"] = "; ".join(why)
        runs.append(row)

    # each run gets the speed of the last canary before it on its node, as a ratio to that node's median canary
    can = {}
    for r in runs:
        if r["kind"] == "canary" and r.get("time_s") not in ("", None):
            can.setdefault(r["node"], []).append(float(r["time_s"]))
    med = {n: statistics.median(v) for n, v in can.items()}
    last = {}
    for r in runs:
        if r["kind"] == "canary" and r.get("time_s") not in ("", None):
            last[r["node"]] = float(r["time_s"]) / med[r["node"]]
        r["canary_ratio"] = round(last[r["node"]], 3) if r["node"] in last else ""
        if r["canary_ratio"] != "" and r["canary_ratio"] > 1.10:
            r["flag"] = (r["flag"] + "; " if r["flag"] else "") + f"server {r['canary_ratio']}x slower than usual"
        if r["flag"]:
            bad.append({"id": r["id"], "flag": r["flag"]})

    keys = []
    for r in runs:
        keys += [k for k in r if k not in keys]
    write(f"{R}/all_runs.csv", runs, keys)
    write(f"{R}/all_lps.csv", lps_all, list(lps_all[0]) if lps_all else ["id"])
    write(f"{R}/anomalies.csv", bad, ["id", "flag"])
    done = sum("exit" in r for r in runs)
    print(f"{len(man)} runs in the manifest, {done} finished, {len(bad)} flagged (see {R}/anomalies.csv)")


def write(path, rows, keys):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
