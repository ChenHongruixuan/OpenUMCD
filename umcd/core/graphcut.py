"""Minimum cuts for two labels."""
from __future__ import annotations

import numpy as np


class Graph:
    """Nodes 0 ... n - 1 with undirected edges (E, 2) and weights >= 0; repeated edges add up. The costs of the labels can change from cut to cut."""

    def __init__(self, n, edges, weights):
        from scipy.sparse import coo_matrix
        self.n, s, t = n, n, n + 1
        i, j = np.asarray(edges).T
        w = np.asarray(weights, np.float64)
        self.strongest = float(np.bincount(np.r_[i, j], np.r_[w, w], n).max(initial=0))
        # source side = label 1: such a node cuts its edge to the sink (cost of label 1), the others the one from the source (cost of label 0)
        row, col = np.concatenate([np.full(n, s), np.arange(n), i, j]), np.concatenate([np.arange(n), np.full(n, t), j, i])
        self.capacity = coo_matrix((np.concatenate([np.ones(2 * n), w, w]), (row, col)), shape=(n + 2, n + 2)).tocsr()
        self.capacity.sort_indices()
        self.source = np.arange(*self.capacity.indptr[s:s + 2])                        # places of the edges from the source and to the sink
        self.sink = self.capacity.indptr[1:n + 1] - 1

    def labels(self, cost0, cost1) -> np.ndarray:
        """Labels (False: 0, True: 1) that minimise  sum_i cost_label(i)[i] + sum_e weights[e] * [labels of edges[e] differ]. The costs can have any sign."""
        from scipy.sparse.csgraph import breadth_first_order, maximum_flow
        c0, c1 = np.asarray(cost0, np.float64), np.asarray(cost1, np.float64)
        base = np.minimum(c0, c1)
        c0, c1 = c0 - base, c1 - base                                                  # one of the two is zero
        top = max(c0.sum(), c1.sum(), 1e-12)                                           # upper bound of the flow
        scale = (2 ** 31 - 2) / 2 / max(top, self.strongest + max(c0.max(), c1.max()))
        cap = self.capacity.copy()
        cap.data = np.minimum(cap.data, top)
        cap.data[self.source], cap.data[self.sink] = c0, c1
        cap.data = np.round(cap.data * scale).astype(np.int32)
        rest = (cap - maximum_flow(cap, self.n, self.n + 1).flow).tocsr()
        rest.data[rest.data < 0] = 0
        rest.eliminate_zeros()
        side = np.zeros(self.n + 2, bool)
        side[breadth_first_order(rest, self.n, return_predecessors=False)] = True
        return side[:self.n]


def two_labels(cost0, cost1, edges, weights) -> np.ndarray:
    """One cut: see Graph and Graph.labels."""
    return Graph(len(cost0), edges, weights).labels(cost0, cost1)


def quadratic(linear, edges, products, start=None, trust=0.1, steps=100) -> np.ndarray:
    """x in {0, 1}^N with a low value of  sum_i linear[i] x_i + sum_e products[e] x_i x_j,  (i, j) = edges[e], for products of any sign.

    Products above zero cannot be handled by a cut. They are replaced by their linear approximation around the current x, and the cut is found with
    an additional cost for every x_i that changes: local submodular approximation in a trust region (Gorelick et al., Submodularization for
    binary pairwise energies, CVPR 2014). start: first x; trust: first value of the additional cost."""
    from scipy.sparse import coo_matrix, triu
    n = len(linear)
    q = coo_matrix((products, np.asarray(edges).T), (n, n)).tocsr()
    q = triu(q + q.T, 1).tocoo()                                                       # one entry for every pair of nodes
    neg = q.data < 0
    i, j, w = q.row[neg], q.col[neg], -q.data[neg] / 2                                 # p x_i x_j = p / 2 (x_i + x_j) - p / 2 [x_i != x_j]
    u = np.asarray(linear, np.float64) - np.bincount(np.r_[i, j], np.r_[w, w], n)
    r = coo_matrix((q.data[~neg], (q.row[~neg], q.col[~neg])), (n, n)).tocsr()
    r = r + r.T
    graph, zero = Graph(n, np.stack([i, j], 1), w), np.zeros(n)
    borders = lambda x: w[x[i] != x[j]].sum()
    energy = lambda x: u[x].sum() + (r @ x)[x].sum() / 2 + borders(x)
    x = u < 0 if start is None else np.asarray(start, bool)
    e = energy(x)
    for _ in range(steps):
        a = u + r @ x                                                                  # costs of x_i = 1 in the approximation
        cut = lambda t: graph.labels(zero + t * x, a + t * ~x)
        y = cut(trust)
        smallest = (y == x).all()
        if smallest:                                                                   # the smallest step that the approximation allows
            y, lo, hi = cut(1e-9), 1e-9, trust
            while hi - lo > 1e-3 * hi and (y != x).any():
                z = cut((lo + hi) / 2)
                if (z == x).all():
                    hi = (lo + hi) / 2
                else:
                    y, lo = z, (lo + hi) / 2
            trust = lo
        gain, expected = e - energy(y), a[x].sum() + borders(x) - a[y].sum() - borders(y)
        if gain > 0:
            x, e = y, e - gain
        elif smallest:
            break
        trust = trust / 2 if gain > expected / 4 else trust * 2
    return x
