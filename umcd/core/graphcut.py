"""Minimum cut for two labels."""
from __future__ import annotations

import numpy as np


def two_labels(cost0, cost1, edges, weights) -> np.ndarray:
    """Labels (False: 0, True: 1) that minimise  sum_i cost_label(i)[i] + sum_e weights[e] * [labels of edges[e] differ].

    cost0, cost1: (N,) costs of label 0 and 1, any sign. edges: (E, 2) undirected, weights >= 0; repeated edges add up."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n = len(cost0)
    c0, c1 = np.asarray(cost0, np.float64), np.asarray(cost1, np.float64)
    base = np.minimum(c0, c1)
    c0, c1 = c0 - base, c1 - base                                                  # one of the two is zero
    s, t = n, n + 1
    i, j = np.asarray(edges).T
    w = np.asarray(weights, np.float64)
    top = max(c0.sum(), c1.sum(), 1e-12)                                           # upper bound of the flow
    w = np.minimum(w, top)
    scale = (2 ** 31 - 2) / 2 / max(top, float(np.bincount(np.r_[i, j], np.r_[w, w], n).max(initial=0)) + max(c0.max(), c1.max()))
    # source side = label 1: such a node cuts its edge to the sink (cost of label 1), the others the one from the source (cost of label 0)
    row, col = np.concatenate([np.full(n, s), np.arange(n), i, j]), np.concatenate([np.arange(n), np.full(n, t), j, i])
    cap = coo_matrix((np.concatenate([c0, c1, w, w]) * scale, (row, col)), shape=(n + 2, n + 2)).tocsr()
    cap.data = np.round(cap.data).astype(np.int32)
    cap = cap.astype(np.int32)
    flow = maximum_flow(cap, s, t).flow
    rest = (cap - flow).tocsr()
    rest.data[rest.data < 0] = 0
    rest.eliminate_zeros()
    side = np.zeros(n + 2, bool)
    side[breadth_first_order(rest, s, return_predecessors=False)] = True
    return side[:n]
