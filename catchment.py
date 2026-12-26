"""Water movement between grid cells: overland flow, the water table,
groundwater and the stream channel.

Everything here is compiled with Numba when it is available (see
:mod:`richards`).  Grids are flattened row by row.  Depths are metres of water
over a cell unless a name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

import terrain
from richards import njit, prange

_G = 9.81
_DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
_DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
_DIST = np.array([2**0.5, 1.0, 2**0.5, 1.0, 1.0, 2**0.5, 1.0, 2**0.5])


# ---------------------------------------------------------------------------
# Overland flow (FD8 directions, Darcy–Weisbach speed)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _speed(depth, slope, f):
    if depth <= 0.0:
        return 0.0
    return (8.0 * _G * depth * max(slope, 1.0e-6) / max(f, 1.0e-6)) ** 0.5


@njit(cache=True)
def route_overland(
    h, source, z, slope_grid, static_weights, use_surface, f_grid, storage,
    active, channel, walls, nrows, ncols, dx, duration, cfl, dt_min, exponent,
    vx, vy, captured,
):
    """Advance overland depth *h* in place over *duration* seconds.

    With ``use_surface`` the directions follow the water surface ``z + h`` and
    are updated every sub-step, so hollows fill and spill.  Water reaching a
    *channel* cell is added to *captured* and leaves the surface.  With
    ``walls`` nothing crosses into inactive cells or off the grid.
    Returns ``False`` if the sub-step limit was reached.
    """
    ncell = nrows * ncols
    w = np.zeros((ncell, 8))
    slope = np.zeros(ncell)
    drop = np.zeros(ncell)
    kind = np.zeros(ncell, dtype=np.int8)  # 0 no exit, 1 has receivers, 2 grid-edge outlet
    out = np.zeros(ncell)
    dh = np.zeros(ncell)
    left = duration
    n_iter = 0
    while left > 1.0e-9:
        n_iter += 1
        if n_iter > 200000:
            return False
        for a in range(ncell):
            if not active[a] or (channel[a] and use_surface):
                kind[a] = 0
                continue
            r, c = a // ncols, a % ncols
            total = 0.0
            max_drop = 0.0
            s_sum = 0.0
            for d in range(8):
                w[a, d] = 0.0
                i, j = r + _DR[d], c + _DC[d]
                if i < 0 or i >= nrows or j < 0 or j >= ncols:
                    continue
                b = i * ncols + j
                if walls and not active[b]:
                    continue
                if use_surface:
                    g = (z[a] + h[a] - z[b] - h[b]) / (dx * _DIST[d])
                    if g > 0.0:
                        w[a, d] = g**exponent
                        total += w[a, d]
                        s_sum += w[a, d] * g
                        max_drop = max(max_drop, g * dx * _DIST[d])
                else:
                    w[a, d] = static_weights[a, d]
                    total += w[a, d]
            if total > 0.0:
                kind[a] = 1
                if use_surface:
                    for d in range(8):
                        w[a, d] /= total
                    slope[a] = s_sum / total
                    drop[a] = max_drop
                else:
                    slope[a] = slope_grid[a]
                    drop[a] = 1.0e300
            elif (r == 0 or c == 0 or r == nrows - 1 or c == ncols - 1) and not walls:
                kind[a] = 2
                slope[a] = slope_grid[a]
                drop[a] = 1.0e300
            else:
                kind[a] = 0
        # Sub-step from the CFL condition, now and at the depth reached by its end
        dt = left
        for attempt in range(3):
            v = 0.0
            ahead = 0.0 if attempt == 0 else dt
            for a in range(ncell):
                if kind[a]:
                    v = max(v, _speed(h[a] + source[a] * ahead - storage[a], slope[a], f_grid[a]))
            if v > 0.0:
                dt = min(dt, max(cfl * dx / v, dt_min))
        for a in range(ncell):
            dh[a] = source[a] * dt if active[a] else 0.0
            out[a] = 0.0
        for a in range(ncell):
            if not kind[a]:
                continue
            mobile = h[a] - storage[a]
            if mobile <= 0.0:
                continue
            q = min(_speed(mobile, slope[a], f_grid[a]) * mobile / dx * dt, mobile)
            if kind[a] == 1:
                q = min(q, 0.5 * drop[a])
            out[a] = q
            dh[a] -= q
            if kind[a] == 1:
                r, c = a // ncols, a % ncols
                for d in range(8):
                    if w[a, d] > 0.0:
                        share = q * w[a, d]
                        dh[(r + _DR[d]) * ncols + c + _DC[d]] += share
                        vx[a] += share * _DC[d] / duration
                        vy[a] -= share * _DR[d] / duration
        for a in range(ncell):
            h[a] = max(h[a] + dh[a], 0.0)
            if not active[a]:
                h[a] = 0.0
            elif channel[a]:
                captured[a] += h[a]
                h[a] = 0.0
        left -= dt
    return True


# ---------------------------------------------------------------------------
# Lateral flow driven by the water table
# ---------------------------------------------------------------------------

@njit(cache=True)
def _water(h, i, a, theta_r, theta_s, alpha, n, ss):
    if h >= 0.0:
        return theta_s[a, i] + ss * h
    return theta_r[a, i] + (theta_s[a, i] - theta_r[a, i]) * (
        1.0 + (-alpha[a, i] * h) ** n[a, i]) ** (1.0 / n[a, i] - 1.0)


@njit(cache=True)
def _wet_layers(a, heads, wt, nz, dz):
    """Number of layers, counted from the base, that hold the water table."""
    count = 0
    while count < nz and heads[a, nz - 1 - count] >= -0.5 * dz and wt > count * dz:
        count += 1
    return count


@njit(cache=True)
def _released(a, drop, count, heads, theta_r, theta_s, alpha, n, ss, nz, dz):
    """Water (m) given up when the table falls by *drop*: every layer that held
    the table loses that much pressure."""
    total = 0.0
    for j in range(count):
        i = nz - 1 - j
        total += (_water(heads[a, i], i, a, theta_r, theta_s, alpha, n, ss)
                  - _water(heads[a, i] - drop, i, a, theta_r, theta_s, alpha, n, ss))
    return total * dz


@njit(cache=True)
def _interp(table, x):
    """Linear interpolation in a table with unit spacing."""
    i = min(int(x), table.size - 2)
    return table[i] + (x - i) * (table[i + 1] - table[i])


@njit(cache=True)
def _taken_up(a, y, wt, count, air, ss, nz, dz):
    """Water (m) needed to raise the table from *wt* to height *y*: the real air
    space of the layers it passes, elastic storage, and open water above ground."""
    total = 0.0
    for j in range(nz):
        low = max(j * dz, wt)
        top = (j + 1) * dz
        if y <= low or top <= low:
            if y <= low:
                break
            continue
        total += air[a, j] * min((y - low) / (top - low), 1.0)
    total += ss * count * dz * (y - wt)
    return total + max(y - max(nz * dz, wt), 0.0)


@njit(cache=True)
def _remove_water(a, volume, wt, count, heads, theta_r, theta_s, alpha, n, ss, nz, dz):
    """Lower the water table of column *a* by exactly *volume* (m)."""
    lo, hi = 0.0, wt
    while _released(a, hi, count, heads, theta_r, theta_s, alpha, n, ss, nz, dz) < volume and hi < 1.0e6:
        hi *= 2.0
    f_lo = -volume
    f_hi = _released(a, hi, count, heads, theta_r, theta_s, alpha, n, ss, nz, dz) - volume
    drop = hi
    side = 0
    for _ in range(100):               # regula falsi (Illinois)
        drop = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        f = _released(a, drop, count, heads, theta_r, theta_s, alpha, n, ss, nz, dz) - volume
        if abs(f) < 1.0e-13:
            break
        if f > 0.0:
            hi, f_hi = drop, f
            if side == 1:
                f_lo *= 0.5
            side = 1
        else:
            lo, f_lo = drop, f
            if side == -1:
                f_hi *= 0.5
            side = -1
    for j in range(count):
        heads[a, nz - 1 - j] -= drop


@njit(cache=True)
def _add_water(a, volume, wt, count, air, heads, theta_r, theta_s, alpha, n, ss, nz, dz):
    """Raise the water table of column *a* by *volume* (m); returns the excess
    that comes out at the surface."""
    left = volume
    height = wt
    for j in range(nz):
        i = nz - 1 - j
        top = (j + 1) * dz
        if top <= wt:
            continue
        if left <= 0.0:
            break
        if air[a, j] <= left:
            left -= air[a, j]
            height = top
            heads[a, i] = max(heads[a, i], 0.0)
        else:
            full = _water(heads[a, i], i, a, theta_r, theta_s, alpha, n, 0.0) + left / dz
            se = (full - theta_r[a, i]) / (theta_s[a, i] - theta_r[a, i])
            m = 1.0 - 1.0 / n[a, i]
            heads[a, i] = 0.0 if se >= 1.0 else -((se ** (-1.0 / m) - 1.0) ** (1.0 / n[a, i])) / alpha[a, i]
            height = max(height, j * dz) + (top - max(height, j * dz)) * left / air[a, j]
            left = 0.0
            break
    # Pressure below the new table, paid for from the same water
    rise = height - wt
    if rise > 0.0 and ss > 0.0:
        spent = 0.0
        for j in range(nz):
            i = nz - 1 - j
            if (j + 1) * dz > height or heads[a, i] < 0.0:
                break
            gain = max(height - (j + 0.5) * dz - heads[a, i], 0.0) if j >= count else rise
            heads[a, i] += gain
            spent += ss * gain * dz
        left -= spent
        if left < 0.0:      # nothing spare: the table ends up very slightly lower
            _remove_water(a, -left, height, _wet_layers(a, heads, height, nz, dz), heads,
                          theta_r, theta_s, alpha, n, ss, nz, dz)
            left = 0.0
    return left


@njit(cache=True)
def lateral_flow(
    heads, z, theta_r, theta_s, alpha, n, ks, ss, dz, multiplier, active, channel, stage_depth,
    nrows, ncols, dx, duration, out_depth, to_channel, in_depth, seepage,
):
    """Move water between columns along the water-table slope (Darcy).

    The water table in each cell is the pressure at the column base.  Flow goes
    to the four side neighbours and, in channel cells, into the stream when the
    water table is above the water level in the channel.

    The step is implicit: flow is driven by the water table at the *end* of the
    step.  The storage curve of each column - what it releases as its table
    falls, and the air space it has left to fill - is used both to find that
    table and to update ``heads``, so the scheme conserves water and stays
    stable on fine grids and in very permeable soils.

    ``heads`` is updated in place.  Water that no longer fits in a column is
    returned in ``seepage``.  All exchanges are depths (m) over the cell.
    Returns ``False`` if the water-table iteration did not settle.
    """
    ncell, nz = heads.shape
    depth = nz * dz
    wt = np.zeros(ncell)             # water-table height above the column base
    level = np.zeros(ncell)          # its elevation now ...
    new = np.zeros(ncell)            # ... and at the end of the step
    cond = np.zeros(ncell)           # transmissivity * duration / cell area
    count = np.zeros(ncell, dtype=np.int64)
    air = np.zeros((ncell, nz))      # air space by layer, from the base up
    release = np.zeros((ncell, nz + 1))  # water released for falls of 0 ... wt
    sides_r = (-1, 1, 0, 0)
    sides_c = (0, 0, -1, 1)
    any_wet = False
    for a in range(ncell):
        out_depth[a] = to_channel[a] = in_depth[a] = seepage[a] = 0.0
        if not active[a]:
            continue
        wt[a] = max(heads[a, nz - 1] + 0.5 * dz, 0.0)
        count[a] = _wet_layers(a, heads, wt[a], nz, dz)
        level[a] = new[a] = z[a] - depth + wt[a]
        for j in range(count[a]):
            cond[a] += ks[a, nz - 1 - j] * min(wt[a] - j * dz, dz)
        cond[a] *= multiplier * duration / (dx * dx)
        any_wet = any_wet or cond[a] > 0.0
    if not any_wet:
        return True
    for a in range(ncell):
        if not active[a]:
            continue
        for j in range(nz):
            i = nz - 1 - j
            if heads[a, i] < 0.0:
                air[a, j] = (theta_s[a, i] - _water(heads[a, i], i, a, theta_r, theta_s, alpha, n, 0.0)) * dz
        if cond[a] > 0.0:
            for k in range(1, nz + 1):
                release[a, k] = _released(a, wt[a] * k / nz, count[a], heads, theta_r, theta_s,
                                          alpha, n, ss, nz, dz)

    # Nonlinear Gauss-Seidel on  storage(new) - storage(now) = inflow - outflow
    settled = False
    for _sweep in range(2000):
        worst = 0.0
        for a in range(ncell):
            if not active[a]:
                continue
            r, c = a // ncols, a % ncols
            # Root of the cell's own balance; it increases with the level, so bisect
            lo = level[a] - wt[a]
            hi = level[a]
            for s in range(4):
                i, j = r + sides_r[s], c + sides_c[s]
                if 0 <= i < nrows and 0 <= j < ncols and active[i * ncols + j]:
                    b = i * ncols + j
                    if cond[b] > 0.0:
                        hi = max(hi, new[b])
            value = new[a]
            if hi - lo < 1.0e-9:
                continue
            value = min(max(value, lo), hi)
            for _ in range(60):
                move = value - level[a]
                if move >= 0.0:
                    f = _taken_up(a, wt[a] + move, wt[a], count[a], air, ss, nz, dz)
                else:
                    f = -_interp(release[a], -move / wt[a] * nz)
                slope = 0.0
                for s in range(4):
                    i, j = r + sides_r[s], c + sides_c[s]
                    if 0 <= i < nrows and 0 <= j < ncols and active[i * ncols + j]:
                        b = i * ncols + j
                        g = cond[a] if value >= new[b] else cond[b]
                        f += g * (value - new[b])
                        slope += g
                if channel[a]:
                    above = value - (z[a] - min(stage_depth[a], depth))
                    if above > 0.0:
                        f += 8.0 * cond[a] * above       # two banks, a quarter cell away on average
                        slope += 8.0 * cond[a]
                if f > 0.0:
                    hi = value
                else:
                    lo = value
                if hi - lo < 1.0e-8 or abs(f) < 1.0e-14:
                    break
                guess = value - f / (slope + 0.02)       # quick step, kept inside the bracket
                value = guess if lo < guess < hi and _ < 6 else 0.5 * (lo + hi)
            worst = max(worst, abs(value - new[a]))
            new[a] = value
        if worst < 1.0e-6:
            settled = True
            break

    # Fluxes from the new levels, highest cell first, so that a cell never
    # passes on more than it can release plus what it has just received
    for a in np.argsort(-new):
        if not active[a] or cond[a] <= 0.0:
            continue
        r, c = a // ncols, a % ncols
        want = 0.0
        for s in range(4):
            i, j = r + sides_r[s], c + sides_c[s]
            if 0 <= i < nrows and 0 <= j < ncols and active[i * ncols + j]:
                want += cond[a] * max(new[a] - new[i * ncols + j], 0.0)
        seep = 0.0
        if channel[a]:
            seep = 8.0 * cond[a] * max(new[a] - z[a] + min(stage_depth[a], depth), 0.0)
        if want + seep <= 0.0:
            continue
        scale = min(1.0, (release[a, nz] + in_depth[a]) / (want + seep))
        for s in range(4):
            i, j = r + sides_r[s], c + sides_c[s]
            if 0 <= i < nrows and 0 <= j < ncols and active[i * ncols + j]:
                b = i * ncols + j
                in_depth[b] += cond[a] * max(new[a] - new[b], 0.0) * scale
        out_depth[a] = want * scale
        to_channel[a] = seep * scale

    for a in range(ncell):
        net = in_depth[a] - out_depth[a] - to_channel[a]
        if net > 0.0:
            seepage[a] = _add_water(a, net, wt[a], count[a], air, heads, theta_r, theta_s, alpha, n, ss, nz, dz)
        elif net < -1.0e-13:
            _remove_water(a, -net, wt[a], count[a], heads, theta_r, theta_s, alpha, n, ss, nz, dz)
    return settled


@njit(parallel=True, cache=True)
def moisture(heads, theta_r, theta_s, alpha, n, out):
    """Water content of every layer of every cell."""
    ncell, nz = heads.shape
    for a in prange(ncell):
        for i in range(nz):
            h = heads[a, i]
            if h >= 0.0:
                out[a, i] = theta_s[a, i]
            else:
                out[a, i] = theta_r[a, i] + (theta_s[a, i] - theta_r[a, i]) * (
                    1.0 + (-alpha[a, i] * h) ** n[a, i]) ** (1.0 / n[a, i] - 1.0)


# ---------------------------------------------------------------------------
# Stream channel
# ---------------------------------------------------------------------------

@njit(cache=True)
def _route_channel(volume, inflow_rate, reach_down, width, length, conveyance, duration, dt_max, mean_out):
    """Kinematic wave down the network, implicit in time (stable for any step).

    Reaches are ordered from upstream to downstream.  Volumes are m3, rates m3/s.
    """
    nreach = volume.size
    steps = max(int(np.ceil(duration / dt_max)), 1)
    dt = duration / steps
    for k in range(nreach):
        mean_out[k] = 0.0
    arriving = np.zeros(nreach)
    for _ in range(steps):
        for k in range(nreach):
            arriving[k] = 0.0
        for k in range(nreach):
            total = volume[k] + dt * (inflow_rate[k] + arriving[k])
            if total <= 0.0:
                volume[k] = 0.0
                continue
            # Solve y * area + dt * conveyance * y^(5/3) = total for depth y (Newton from above)
            plan = width[k] * length[k]
            y = total / plan
            for _it in range(50):
                f = y * plan + dt * conveyance[k] * y ** (5.0 / 3.0) - total
                step = f / (plan + dt * conveyance[k] * (5.0 / 3.0) * y ** (2.0 / 3.0))
                y = max(y - step, 0.0)
                if abs(step) < 1.0e-12:
                    break
            stored = min(y * plan, total)
            q = (total - stored) / dt
            volume[k] = stored
            mean_out[k] += q / steps
            if reach_down[k] >= 0:
                arriving[reach_down[k]] += q


@dataclass
class ChannelConfig:
    """Stream channel settings."""

    enabled: bool = False
    # Smallest upslope area that carries a channel
    threshold_km2: float = 0.25
    manning_n: float = 0.05
    # Bankfull width = coefficient * area_km2 ** exponent
    width_coefficient_m: float = 1.5
    width_exponent: float = 0.5
    # Depth of the stream bed below the cell surface; sets how far the stream
    # can draw down the water table
    bed_depth_m: float = 1.0
    min_slope: float = 1.0e-3
    max_substep_seconds: float = 300.0


class Channel:
    """The stream network of one catchment."""

    def __init__(self, dem: np.ndarray, active: np.ndarray, cell_size_m: float, cfg: ChannelConfig,
                 outlet: Optional[tuple[int, int]] = None):
        self.cfg = cfg
        self.shape = dem.shape
        self.cell_area_m2 = cell_size_m**2
        down, order = terrain.flow_network(dem, active, None if outlet is None else [outlet])
        if outlet is not None and order.size < active.sum():
            raise ValueError(
                f"{int(active.sum()) - order.size} active cells are not connected to the outlet {outlet}.")
        area = terrain.accumulate(down, order, np.where(active, self.cell_area_m2 / 1.0e6, 0.0))
        self.area_km2 = area
        threshold = cfg.threshold_km2
        if outlet is not None:
            threshold = min(threshold, float(area[outlet]))
        self.mask = active & (area >= threshold)
        flat = self.mask.ravel()
        cells = order[::-1]
        cells = cells[flat[cells]]                      # upstream to downstream
        self.cells = cells
        self.reach_of = np.full(dem.size, -1, dtype=np.int64)
        self.reach_of[cells] = np.arange(cells.size)
        self.reach_down = np.array([self.reach_of[down[k]] if down[k] >= 0 else -1 for k in cells], dtype=np.int64)
        # Every cell's nearest channel reach going downstream (-1: none)
        self.drains_to = self.reach_of.copy()
        for k in order:
            if self.drains_to[k] < 0 and down[k] >= 0:
                self.drains_to[k] = self.drains_to[down[k]]

        rows, cols = np.divmod(np.arange(dem.size), dem.shape[1])
        z = dem.ravel()
        length = np.full(cells.size, float(cell_size_m))
        slope = np.full(cells.size, np.nan)
        for i, k in enumerate(cells):
            d = down[k]
            if d >= 0:
                length[i] = cell_size_m * np.hypot(rows[k] - rows[d], cols[k] - cols[d])
                slope[i] = (z[k] - z[d]) / length[i]
        # An outlet has no cell below it: use the slope of the reach above
        for i in np.flatnonzero(np.isnan(slope)):
            above = slope[self.reach_down == i]
            slope[i] = np.nanmean(above) if above.size else cfg.min_slope
        self.slope = np.maximum(slope, cfg.min_slope)
        self.length = length
        self.width = cfg.width_coefficient_m * area.ravel()[cells] ** cfg.width_exponent
        self.conveyance = self.width * np.sqrt(self.slope) / cfg.manning_n
        self.volume = np.zeros(cells.size)
        self.discharge = np.zeros(cells.size)

    def reach_at(self, cell: tuple[int, int]) -> int:
        """Index of the reach at (row, column); raises if there is no channel there."""
        reach = int(self.reach_of[cell[0] * self.shape[1] + cell[1]])
        if reach < 0:
            raise ValueError(f"Gauge cell {cell} is not on the stream network; lower threshold_km2.")
        return reach

    def route(self, inflow_m3: np.ndarray, duration_s: float) -> float:
        """Route one step.  *inflow_m3* has one volume per reach.  Mean
        discharge (m3/s) is left in ``self.discharge``; returns the volume
        leaving the network (m3)."""
        _route_channel(self.volume, np.asarray(inflow_m3, float) / duration_s, self.reach_down, self.width,
                       self.length, self.conveyance, float(duration_s),
                       float(self.cfg.max_substep_seconds), self.discharge)
        return float(self.discharge[self.reach_down < 0].sum() * duration_s)


def above_outlet(dem: np.ndarray, outlet: tuple[int, int], gauges: Optional[dict] = None,
                 snap_cells: int = 2, clipped: bool = False) -> tuple[tuple[int, int], dict, np.ndarray]:
    """Find the area draining to an outlet.

    *outlet* and the *gauges* ``{name: (row, column)}`` are first moved to the
    cell with the largest upslope area within *snap_cells*, so a point clicked
    beside a stream still lands on it.  NaN elevations are outside the area.

    Water normally leaves at every edge of the data.  Set *clipped* for a DEM
    already cut to the catchment: then everything drains to the outlet, which
    is moved to the lowest cell within *snap_cells*.

    Returns ``(outlet cell, gauge cells, catchment mask)``.
    """
    finite = np.isfinite(dem)

    def snap(name, cell, score):
        row, col = cell
        if not (0 <= row < dem.shape[0] and 0 <= col < dem.shape[1]):
            raise ValueError(f"{name} is outside the DEM.")
        r0, c0 = max(row - snap_cells, 0), max(col - snap_cells, 0)
        window = np.where(finite, score, -np.inf)[r0:row + snap_cells + 1, c0:col + snap_cells + 1]
        if not np.isfinite(window).any():
            raise ValueError(f"{name} has no elevation data around it.")
        dr, dc = np.unravel_index(int(np.argmax(window)), window.shape)
        return int(r0 + dr), int(c0 + dc)

    if clipped:
        outlet = snap("The outlet", outlet, -dem)
        down, order = terrain.flow_network(dem, outlets=[outlet])
    else:
        down, order = terrain.flow_network(dem)
    area = terrain.accumulate(down, order, np.where(finite, 1.0, 0.0))
    if not clipped:
        outlet = snap("The outlet", outlet, area)
    mask = terrain.upslope_mask(down, order, outlet, dem.shape)
    cells = {name: snap(f"Gauge {name}", cell, area) for name, cell in (gauges or {}).items()}
    for name, cell in cells.items():
        if not mask[cell]:
            raise ValueError(f"Gauge {name} is not upstream of the outlet.")
    return outlet, cells, mask


# ---------------------------------------------------------------------------
# Groundwater
# ---------------------------------------------------------------------------

@dataclass
class GroundwaterConfig:
    """Linear groundwater store under each cell, fed by column drainage."""

    enabled: bool = False
    residence_days: float = 60.0
    initial_storage_mm: float = 0.0


def drain_groundwater(storage: np.ndarray, recharge_m: np.ndarray, duration_s: float,
                      residence_days: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact step of dS/dt = R - S/T.  Returns (new storage, baseflow), in metres."""
    t = residence_days * 86400.0
    keep = np.exp(-duration_s / t)
    new = storage * keep + recharge_m * (t / duration_s) * (1.0 - keep)
    return new, storage + recharge_m - new
