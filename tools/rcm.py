#!/usr/bin/env python3
"""rcm.py model.mps out.mps   writes the same LP with rows and columns in RCM order (needs scipy).

RCM on the bipartite graph [0 A; A' 0], as in the SparseViz runs, but with SciPy's RCM, for machines without
SparseViz. The two orders are not identical, so do not mix their timings in one table.
"""
import os, sys, tempfile
from array import array

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sv import entries, read, reorder

src, dst = sys.argv[1:3]
_, rows, cols, _ = read(src)
m, n = len(rows), len(cols)
ij = np.array(list(entries(rows, cols)))
A = csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(m, n))
order = reverse_cuthill_mckee(bmat([[None, A], [A.T, None]], format="csr"), symmetric_mode=True)
new = np.empty(m + n, dtype=np.uint32)
new[order] = np.arange(m + n, dtype=np.uint32)  # vertex v goes to new[v]; 2(m+n) numbers = sv.py's bip form
with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(dst)), suffix=".bin") as f:
    f.write(array("I", new.tolist() * 2).tobytes())
    f.flush()
    reorder(src, f.name, dst)
