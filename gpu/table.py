#!/usr/bin/env python3
"""table.py OUT_DIR   medians over the repetitions of gpu/sweep.sh, as markdown."""
import glob, os, re, statistics, sys
from collections import defaultdict

t, solved = defaultdict(list), {}
for p in sorted(glob.glob(sys.argv[1] + "/*.log")):
    kind, model = re.match(r"(solve|fixed)-(.+)-r\d+\.log$", os.path.basename(p)).groups()
    for b, s, ok, n, ms in re.findall(r"# chunk (\d+): time total ([\d.]+) s, solved (\d+)/(\d+),.*?per LP-iter ([\d.]+) ms",
                                      open(p).read()):
        t[kind, model, int(b)].append((float(s), float(ms)))
        solved[kind, model, int(b)] = ok == n
med = {k: (statistics.median(a for a, _ in v), statistics.median(b for _, b in v)) for k, v in t.items()}
spread = {k: 100 * (max(a for a, _ in v) / min(a for a, _ in v) - 1) for k, v in t.items()}

print("## Solved to 1e-4: seconds (speedup vs batch 1)\n")
batches = sorted({b for k, _, b in med if k == "solve"})
print("| model | " + " | ".join(f"B{b}" for b in batches) + " | max spread |\n|" + "---|" * (len(batches) + 2))
for m in sorted({m for k, m, _ in med if k == "solve"}):
    row = []
    for b in batches:
        k = ("solve", m, b)
        row.append(f"{med[k][0]:.2f} ({med['solve', m, 1][0] / med[k][0]:.2f}x)" + ("" if solved[k] else " NOT ALL SOLVED") if k in med else "")
    print(f"| {m} | " + " | ".join(row) + f" | {max(spread['solve', m, b] for b in batches if ('solve', m, b) in med):.0f}% |")

print("\n## 400 iterations, original order vs RCM: ms per LP-iteration, original / RCM (> 1 = RCM faster)\n")
batches = sorted({b for k, _, b in med if k == "fixed"})
print("| model | " + " | ".join(f"B{b}" for b in batches) + " |\n|" + "---|" * (len(batches) + 1))
for m in sorted({m for k, m, _ in med if k == "fixed" and not m.endswith("__RCM")}):
    row = []
    for b in batches:
        a, r = med.get(("fixed", m, b)), med.get(("fixed", m + "__RCM", b))
        row.append(f"{a[1]:.4f} / {r[1]:.4f} = {a[1] / r[1]:.2f}" if a and r else f"{a[1]:.4f}" if a else "")
    print(f"| {m} | " + " | ".join(row) + " |")
