"""Exact k-nearest-neighbour search for points on an integer grid, on CPU or GPU.

Points are bucketed into square blocks sized so each holds about two points on
average. Each query looks at the blocks within `r` of its own, takes the k
closest candidates, and accepts them if the k-th is close enough that nothing
outside the searched blocks could beat it. Queries that fail retry with `r`
doubled. Everything is whole-array operations, so it runs on numpy or CuPy.
"""

from __future__ import annotations

import math

import numpy as np

MAX_CANDIDATES = 1 << 23  # bound on (query, candidate) pairs held in memory at once


def knn(xp, points, queries, k: int, width: int, height: int, wrap: bool, exclude_self: bool = False):
    """The k points nearest each query (Euclidean; around the edges if `wrap`).

    points: (P, 2) integer cells, all distinct. queries: (Q, 2) integer cells.
    exclude_self: ignore a point on the query's own cell.

    Returns (indices, squared distances), each (Q, k), nearest first. Where fewer
    than k points exist the index is P and the distance is larger than any real one.
    """
    n_points, n_queries = len(points), len(queries)
    max_d2 = width * width + height * height
    idx = xp.full((n_queries, k), n_points, dtype=xp.int64)
    d2 = xp.full((n_queries, k), max_d2 + 1, dtype=xp.int64)
    if n_points == 0 or n_queries == 0:
        return idx, d2

    # Bucket points by block, sorted so each block's points are contiguous.
    size = max(1, math.ceil(math.sqrt(width * height * 2 / n_points)))
    nbx, nby = -(-width // size), -(-height // size)
    block = (points[:, 1] // size) * nbx + points[:, 0] // size
    order = xp.argsort(block)
    block_sorted = block[order]
    all_blocks = xp.arange(nbx * nby)
    starts = xp.searchsorted(block_sorted, all_blocks, side="left")
    counts = xp.searchsorted(block_sorted, all_blocks, side="right") - starts
    px, py = points[order, 0], points[order, 1]

    pending = xp.arange(n_queries)
    r = 1
    while len(pending):
        whole_x, cols = _block_range(xp, queries[pending, 0] // size, r, nbx, wrap)
        whole_y, rows = _block_range(xp, queries[pending, 1] // size, r, nby, wrap)
        valid = (rows[:, :, None] >= 0) & (cols[:, None, :] >= 0)
        blocks = xp.where(valid, rows[:, :, None] * nbx + cols[:, None, :], 0).reshape(len(pending), -1)
        cnt = xp.where(valid.reshape(len(pending), -1), counts[blocks], 0)
        st = starts[blocks]

        idx[pending] = n_points
        d2[pending] = max_d2 + 1
        for lo, hi in _chunks(xp, cnt.sum(axis=1)):
            _nearest_in_blocks(
                xp, cnt[lo:hi], st[lo:hi], pending[lo:hi], queries, px, py, order,
                k, width, height, wrap, exclude_self, max_d2, idx, d2,
            )  # fmt: skip

        if whole_x and whole_y:
            break
        # Anything within `reach` of the query lies inside the searched blocks.
        reach = xp.minimum(
            _reach(xp, queries[pending, 0], r, size, nbx, width, wrap),
            _reach(xp, queries[pending, 1], r, size, nby, height, wrap),
        )
        done = d2[pending, k - 1] <= reach * reach
        pending = pending[~done]
        r *= 2
    return idx, d2


def _block_range(xp, qb, r: int, n_blocks: int, wrap: bool):
    """Block indices within r of each query's block; -1 marks one off the grid.

    Returns (covers the whole axis, (Q, m) array of indices).
    """
    if (2 * r + 1 >= n_blocks) if wrap else (r >= n_blocks - 1):
        return True, xp.broadcast_to(xp.arange(n_blocks), (len(qb), n_blocks))
    b = qb[:, None] + xp.arange(-r, r + 1)
    if wrap:
        return False, b % n_blocks
    return False, xp.where((b >= 0) & (b < n_blocks), b, -1)


def _reach(xp, q, r: int, size: int, n_blocks: int, extent: int, wrap: bool):
    """Along one axis, how far the searched blocks extend from each query (the nearer side).

    Blocks are `size` wide except the last, which may be narrower. On a bounded
    grid nothing lies past the edge, so a block off the grid counts as unbounded.
    """
    b = q // size
    offsets = xp.arange(1, r + 1)
    last = extent - (n_blocks - 1) * size

    def widths(cols):
        if wrap:
            cols = cols % n_blocks
        w = xp.where(cols == n_blocks - 1, last, size)
        if not wrap:
            w = xp.where((cols < 0) | (cols >= n_blocks), extent, w)
        return w.sum(axis=1)

    own_start, own_end = b * size, xp.minimum((b + 1) * size, extent)
    left = q - own_start + widths(b[:, None] - offsets)
    right = own_end - 1 - q + widths(b[:, None] + offsets)
    return xp.minimum(left, right)


def _chunks(xp, per_query):
    """Split the queries into consecutive ranges of at most MAX_CANDIDATES candidates."""
    csum = xp.cumsum(per_query)
    total = int(csum[-1])
    n = max(1, math.ceil(total / MAX_CANDIDATES))
    cuts = xp.searchsorted(csum, xp.arange(1, n) * MAX_CANDIDATES).tolist()
    edges = sorted({0, *cuts, len(per_query)})
    return list(zip(edges, edges[1:]))


def _nearest_in_blocks(
    xp, cnt, st, rows, queries, px, py, order, k, width, height, wrap, exclude_self, max_d2, idx, d2
):
    """For the queries `rows`, write the k nearest of their candidate points into idx/d2."""
    n_blocks = cnt.shape[1]
    cnt, st = cnt.ravel(), st.ravel()
    ends = xp.cumsum(cnt)
    total = int(ends[-1]) if len(ends) else 0
    if total == 0:
        return

    # One entry per (query, candidate point) pair.
    pos = xp.arange(total)
    seg = xp.searchsorted(ends, pos, side="right")
    cand = st[seg] + pos - (ends - cnt)[seg]
    local = seg // n_blocks
    q = rows[local]

    dx = xp.abs(px[cand] - queries[q, 0])
    dy = xp.abs(py[cand] - queries[q, 1])
    if wrap:
        dx = xp.minimum(dx, width - dx)
        dy = xp.minimum(dy, height - dy)
    dist = dx * dx + dy * dy
    if exclude_self:
        dist = xp.where(dist == 0, max_d2 + 1, dist)

    # Sort by (query, distance) and keep the first k of each query.
    o = xp.argsort(local * (max_d2 + 2) + dist)
    local, dist, cand = local[o], dist[o], cand[o]
    rank = xp.arange(total) - xp.searchsorted(local, local, side="left")
    take = (rank < k) & (dist <= max_d2)
    out_rows, out_rank = rows[local[take]], rank[take]
    idx[out_rows, out_rank] = order[cand[take]]
    d2[out_rows, out_rank] = dist[take]


def reference_knn(points, queries, k, width, height, wrap, exclude_self=False):
    """Brute-force version for tests: squared distances only, (Q, k)."""
    points, queries = np.asarray(points), np.asarray(queries)
    dx = np.abs(queries[:, None, 0] - points[None, :, 0])
    dy = np.abs(queries[:, None, 1] - points[None, :, 1])
    if wrap:
        dx, dy = np.minimum(dx, width - dx), np.minimum(dy, height - dy)
    dist = dx * dx + dy * dy
    max_d2 = width * width + height * height
    if exclude_self:
        dist = np.where(dist == 0, max_d2 + 1, dist)
    dist = np.sort(dist, axis=1)[:, :k]
    dist = np.where(dist > max_d2, max_d2 + 1, dist)
    pad = np.full((len(queries), max(0, k - dist.shape[1])), max_d2 + 1)
    return np.concatenate([dist, pad], axis=1)
