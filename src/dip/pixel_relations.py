"""Basic pixel relationships (slides: 'Basic Pixel Relationships').

N4(p), ND(p), N8(p), 4-/8-/m-adjacency, and connected-component labelling
with 4- or 8-connectivity, used to analyse representative images.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def n4(x, y):
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def nd(x, y):
    return [(x + 1, y + 1), (x + 1, y - 1), (x - 1, y + 1), (x - 1, y - 1)]


def n8(x, y):
    return n4(x, y) + nd(x, y)


def _inside(shape, p):
    return 0 <= p[0] < shape[0] and 0 <= p[1] < shape[1]


def is_adjacent(img, p, q, V, kind="4"):
    """p and q (both with values in V) are 4-, 8- or m-adjacent."""
    if img[p] not in V or img[q] not in V:
        return False
    if kind == "4":
        return q in n4(*p)
    if kind == "8":
        return q in n8(*p)
    if kind == "m":
        if q in n4(*p):
            return True
        if q in nd(*p):
            common = set(n4(*p)) & set(n4(*q))
            return not any(_inside(img.shape, c) and img[c] in V for c in common)
        return False
    raise ValueError(kind)


def neighborhood(img, x, y, size=3):
    """The size x size neighbourhood values around (x, y) (for manual traces)."""
    a = size // 2
    return np.asarray(img)[max(0, x - a): x + a + 1, max(0, y - a): y + a + 1]


def label_components(binary: np.ndarray, connectivity: int = 4):
    """Connected-component labelling by breadth-first search.
    Returns (labels, number_of_components)."""
    b = np.asarray(binary).astype(bool)
    labels = np.zeros(b.shape, dtype=np.int32)
    neigh = n4 if connectivity == 4 else n8
    cur = 0
    for x0, y0 in zip(*np.nonzero(b)):
        if labels[x0, y0]:
            continue
        cur += 1
        labels[x0, y0] = cur
        q = deque([(x0, y0)])
        while q:
            x, y = q.popleft()
            for p in neigh(x, y):
                if _inside(b.shape, p) and b[p] and not labels[p]:
                    labels[p] = cur
                    q.append(p)
    return labels, cur
