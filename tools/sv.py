#!/usr/bin/env python3
"""Bridge between our .mps files and SparseViz. Touches neither the solver nor SparseViz.

  sv.py mtx     model.mps model.mtx               constraint matrix A (m x n) as Matrix Market, for SparseViz
  sv.py bip     model.mps model_bip.mtx           bipartite graph [0 A; A^T 0] (symmetric, m+n vertices) instead of A
  sv.py reorder model.mps Order_model.bin out.mps [rows]  the same LP with rows and columns in SparseViz's order;
                                                   rows: reorder only the rows, columns keep their order
  sv.py random  model.mps out.bin [seed]           a random row and column order in the same .bin format (control)
  sv.py stats   model.mps                          locality of A: mean row/column span and mean jump between reads

Order_model.bin is what SparseViz exports: uint32 row_new[m], then uint32 col_new[n]; row_new[i] = new position
of row i. For a bip ordering (2(m+n) numbers) the first m+n give the vertex order; rows keep the relative order of
vertices 0..m-1, columns that of vertices m..m+n-1. Row i is the i-th non-objective row in ROWS, column j the j-th column in COLUMNS (our reader's order).
"""
import os
import sys
from array import array


def read(path):
    head, rows, cols, tail = [], [], {}, []  # cols: column name -> its lines, in file order
    sec = None
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if not line[0].isspace():  # section header
            sec = t[0]
            if sec != "COLUMNS":
                (head if sec in ("NAME", "ROWS", "OBJSENSE") else tail).append(line)
        elif sec == "ROWS":
            (head if t[0] == "N" else rows).append(line)
        elif sec == "COLUMNS":
            if "'MARKER'" not in line:
                cols.setdefault(t[0], []).append(line)
        else:
            (head if sec == "OBJSENSE" else tail).append(line)
    return head, rows, cols, tail


def entries(rows, cols):  # (i, j) of every nonzero of A
    rid = {l.split()[1]: i for i, l in enumerate(rows)}
    for j, lines in enumerate(cols.values()):
        for l in lines:
            t = l.split()  # "col row val [row val]"
            for r, v in zip(t[1::2], t[2::2]):
                if r in rid and float(v) != 0.0:  # the solver drops explicit zeros too
                    yield rid[r], j


def mtx(src, dst, bip=False):
    head, rows, cols, tail = read(src)
    m, n = len(rows), len(cols)
    nnz = 0
    with open(dst + ".tmp", "w") as f:
        for i, j in entries(rows, cols):
            f.write(f"{m + j + 1} {i + 1}\n" if bip else f"{i + 1} {j + 1}\n")  # bip: lower triangle of [0 A; A^T 0]
            nnz += 1
    with open(dst, "w") as f, open(dst + ".tmp") as g:
        if bip:
            f.write(f"%%MatrixMarket matrix coordinate pattern symmetric\n{m + n} {m + n} {nnz}\n")
        else:
            f.write(f"%%MatrixMarket matrix coordinate pattern general\n{m} {n} {nnz}\n")
        for line in g:
            f.write(line)
    os.remove(dst + ".tmp")
    print(f"{src}: m {len(rows)} n {len(cols)} nnz {nnz} -> {dst}")


def reorder(src, binf, dst, rows_only=False):
    head, rows, cols, tail = read(src)
    m, n = len(rows), len(cols)
    p = array("I")  # uint32
    with open(binf, "rb") as f:
        p.frombytes(f.read())
    if len(p) == 2 * (m + n):  # bip ordering: vertex v goes to p[v]; keep rows' and columns' relative order
        v = sorted(range(m + n), key=lambda k: p[k])
        r, c = array("I", [0] * m), array("I", [0] * n)
        for k, o in enumerate(x for x in v if x < m):
            r[o] = k
        for k, o in enumerate(x - m for x in v if x >= m):
            c[o] = k
    elif len(p) == m + n:
        r, c = p[:m], p[m:]
    else:
        sys.exit(f"{binf}: {len(p)} numbers, expected m + n = {m + n} or 2(m + n) for bip")
    if sorted(r) != list(range(m)) or sorted(c) != list(range(n)):
        sys.exit(f"{binf}: not a permutation")
    if rows_only:
        c = array("I", range(n))
    new_rows, new_cols = [0] * m, [0] * n  # new position -> old index
    for i, k in enumerate(r):
        new_rows[k] = i
    for j, k in enumerate(c):
        new_cols[k] = j
    blocks = list(cols.values())
    with open(dst, "w") as f:
        f.writelines(head)                              # NAME, ROWS, objective row
        f.writelines(rows[i] for i in new_rows)    # constraint rows in the new order
        f.write("COLUMNS\n")
        for j in new_cols:                         # columns in the new order
            f.writelines(blocks[j])
        f.writelines(tail)                              # RHS, RANGES, BOUNDS use names: order does not matter
    print(f"{src} + {binf} -> {dst}")


def random_order(src, dst, seed):
    import random
    head, rows, cols, tail = read(src)
    rng = random.Random(seed)
    r, c = list(range(len(rows))), list(range(len(cols)))
    rng.shuffle(r)
    rng.shuffle(c)
    with open(dst, "wb") as f:
        array("I", r + c).tofile(f)
    print(f"{src}: random order, seed {seed} -> {dst}")


def stats(src):
    head, rows, cols, tail = read(src)
    m, n = len(rows), len(cols)
    byrow, bycol = [[] for _ in range(m)], [[] for _ in range(n)]
    for i, j in entries(rows, cols):
        byrow[i].append(j)
        bycol[j].append(i)

    def loc(lists, size):  # mean span of a row, and mean jump between consecutive reads of x in a CSR sweep
        span, jump, prev, k = 0, 0, 0, 0
        for l in lists:
            if l:
                l.sort()
                span += l[-1] - l[0]
                for j in l:
                    jump += abs(j - prev)
                    prev = j
                k += len(l)
        return span / sum(1 for l in lists if l) / size, jump / k / size

    rs, rj = loc(byrow, n)
    cs, cj = loc(bycol, m)
    print(f"{src}: m {m} n {n} nnz {sum(map(len, byrow))} row_span {rs:.4f} col_span {cs:.4f} row_jump {rj:.4f} "
          f"col_jump {cj:.4f}  (A x: rows of A read x; A' y: columns read y; spans and jumps / n resp. / m)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "mtx":
        mtx(a[1], a[2])
    elif len(a) == 3 and a[0] == "bip":
        mtx(a[1], a[2], bip=True)
    elif len(a) == 2 and a[0] == "stats":
        stats(a[1])
    elif len(a) in (4, 5) and a[0] == "reorder" and a[4:] in ([], ["rows"]):
        reorder(a[1], a[2], a[3], rows_only=len(a) == 5)
    elif len(a) in (3, 4) and a[0] == "random":
        random_order(a[1], a[2], int(a[3]) if len(a) == 4 else 1)
    else:
        sys.exit(__doc__)
