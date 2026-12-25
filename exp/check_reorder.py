#!/usr/bin/env python3
"""check_reorder.py orig.mps ordered.mps ordered.sol natural.sol

Is a solution found on the reordered LP a solution of the original LP?
ordered.sol lists x and y in the reordered file's column and row order. Rows and columns keep their names in
the reordered file, so each value is put back at its original position by name. Then:
  - our solver's kkt mode checks the result on the original LP (same test as for every other solution)
  - it is compared with the Natural run's solution, put back the same way (objective, largest difference)
Prints "## key: value" lines, which parse.py collects.
"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from sv import read  # same MPS reading as the reorder tool


def order(path):  # row names and column names in file order
    _, rows, cols, _ = read(path)
    return [l.split()[1] for l in rows], list(cols)


def load(sol):
    x, y = [], []
    for line in open(sol):
        if line.startswith("variable_value: "):
            x.append(float(line[16:]))
        elif line.startswith("dual_value: "):
            y.append(float(line[12:]))
    return x, y


def back(vals, names, pos):  # vals[k] belongs to names[k]; put it at pos[name]
    out = [0.0] * len(vals)
    for k, v in enumerate(vals):
        out[pos[names[k]]] = v
    return out


def main():
    orig, ordered, sol, nat = sys.argv[1:5]
    exe = os.path.join(HERE, "..", "build", "solve")
    r0, c0 = order(orig)
    r1, c1 = order(ordered)
    if sorted(r0) != sorted(r1) or sorted(c0) != sorted(c1):
        sys.exit("orig and ordered have different rows or columns")
    rpos = {n: i for i, n in enumerate(r0)}
    cpos = {n: j for j, n in enumerate(c0)}
    rn, cn = order(os.path.join(os.path.dirname(ordered), os.path.basename(ordered).split("__")[0] + "__Natural.mps"))
    x, y = load(sol)
    xn, yn = load(nat)
    if len(x) != len(c0) or len(y) != len(r0):
        sys.exit(f"{sol}: {len(x)} x and {len(y)} y values, expected {len(c0)} and {len(r0)}")
    x, y = back(x, c1, cpos), back(y, r1, rpos)
    xn, yn = back(xn, cn, cpos), back(yn, rn, rpos)
    with tempfile.NamedTemporaryFile("w", suffix=".sol", dir="results", delete=False) as f:  # stays in the repo folder
        f.writelines(f"variable_value: {v!r}\n" for v in x)
        f.writelines(f"dual_value: {v!r}\n" for v in y)
    out = subprocess.run([exe, "kkt", orig, "0", "1", "1e-4", f.name], capture_output=True, text=True).stdout
    os.remove(f.name)
    line = out.strip().splitlines()[-1].split(",")  # file,lp,status,rel_p,rel_d,gap,pobj,dobj,y_projected,kkt_ok
    print(f"## kkt_status: {line[2]}")
    for k, v in zip(["kkt_rp", "kkt_rd", "kkt_gap", "kkt_pobj", "kkt_dobj", "kkt_yproj", "kkt_ok"], line[3:]):
        print(f"## {k}: {v}")
    scale = max(1.0, max(abs(v) for v in xn))
    print(f"## max_dx_vs_natural: {max(abs(a - b) for a, b in zip(x, xn)):.3e}")
    print(f"## max_rel_dx_vs_natural: {max(abs(a - b) for a, b in zip(x, xn)) / scale:.3e}")
    print(f"## max_dy_vs_natural: {max((abs(a - b) for a, b in zip(y, yn)), default=0):.3e}")


if __name__ == "__main__":
    main()
