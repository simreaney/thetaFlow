"""Drainage-network tools: flow directions, upslope area and catchment outlines.

All functions work on plain arrays with square cells.  Flow directions come
from a priority-flood (Barnes et al. 2014), so every cell drains to an outlet
even where the DEM has pits or flats.
"""

from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def flow_network(
    dem: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    outlets: Optional[list[tuple[int, int]]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-direction drainage network.

    Parameters
    ----------
    dem : (nrows, ncols) elevations
    active_mask : cells that take part (default: finite DEM cells)
    outlets : cells where water leaves.  Default: every active cell on the grid
        edge or next to an inactive cell.

    Returns
    -------
    downstream : flat int array; index of the receiving cell, ``-1`` at outlets
        and for cells that are inactive or cannot reach an outlet
    order : flat indices from outlets upstream (each cell after its receiver)
    """
    z = np.asarray(dem, float)
    nrows, ncols = z.shape
    active = np.isfinite(z) if active_mask is None else (np.asarray(active_mask, bool) & np.isfinite(z))
    down = np.full(nrows * ncols, -1, dtype=np.int64)
    seen = ~active
    heap: list[tuple[float, float, int, int]] = []
    if outlets is None:
        pad = np.pad(active, 1)
        edge = np.zeros_like(active)
        for dr, dc in _NEIGHBOURS:
            edge |= ~pad[1 + dr:1 + dr + nrows, 1 + dc:1 + dc + ncols]
        outlets = [tuple(rc) for rc in np.argwhere(active & edge)]
    seen = seen.copy()
    for r, c in outlets:
        if not active[r, c]:
            raise ValueError(f"Outlet cell ({r}, {c}) is not active.")
        heapq.heappush(heap, (z[r, c], 0.0, int(r), int(c)))
        seen[r, c] = True

    order = []
    filled = z.copy()
    while heap:
        level, _, r, c = heapq.heappop(heap)
        order.append(r * ncols + c)
        for dr, dc in _NEIGHBOURS:
            i, j = r + dr, c + dc
            if 0 <= i < nrows and 0 <= j < ncols and not seen[i, j]:
                seen[i, j] = True
                filled[i, j] = max(z[i, j], level + 1.0e-5)
                down[i * ncols + j] = r * ncols + c
                heapq.heappush(heap, (filled[i, j], len(order), i, j))

    # Steepest descent on the filled surface; the flood link is the fallback
    order = np.array(order, dtype=np.int64)
    outlet_flat = {r * ncols + c for r, c in outlets}
    for k in order:
        if int(k) in outlet_flat:
            continue
        r, c = divmod(int(k), ncols)
        best = 0.0
        for dr, dc in _NEIGHBOURS:
            i, j = r + dr, c + dc
            if 0 <= i < nrows and 0 <= j < ncols and active[i, j] and seen[i, j]:
                s = (filled[r, c] - filled[i, j]) / np.hypot(dr, dc)
                if s > best:
                    best = s
                    down[k] = i * ncols + j
    order = order[np.argsort(filled.ravel()[order], kind="stable")]
    return down, order


def accumulate(downstream: np.ndarray, order: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Sum *weights* over each cell's upslope area (the cell itself included)."""
    acc = np.asarray(weights, float).ravel().copy()
    for k in order[::-1]:
        d = downstream[k]
        if d >= 0:
            acc[d] += acc[k]
    return acc.reshape(np.shape(weights))


def upslope_mask(downstream: np.ndarray, order: np.ndarray, cell: tuple[int, int],
                 shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of all cells draining through *cell* (row, column)."""
    mask = np.zeros(shape[0] * shape[1], dtype=bool)
    mask[cell[0] * shape[1] + cell[1]] = True
    for k in order:
        d = downstream[k]
        if d >= 0 and mask[d]:
            mask[k] = True
    return mask.reshape(shape)
