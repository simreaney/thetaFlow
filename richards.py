"""Implicit solver for the 1-D mixed-form Richards equation.

This is the one soil engine behind the teaching column, the spatial model and
the QGIS plugin.

* **Mixed form, backward Euler, Newton iteration** (after Celia et al. 1990),
  so water is conserved to the iteration tolerance.
* **Pressure can be positive**: water tables, perched layers and upward
  seepage are part of the solution, not special cases.
* **The soil physics sets infiltration.**  Rain enters until the surface
  saturates; the rest ponds or runs off.  No separate infiltration equation.
* **Adaptive sub-steps** inside each forcing step.

Layers are finite volumes.  Heads sit at layer centres, depth is positive
downward and fluxes are positive downward.  Units are metres and seconds.

The kernels are compiled with Numba when it is installed.  Without Numba the
same code runs as plain Python: identical results, but much slower.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import numba as _nb

    NUMBA_AVAILABLE = True
    njit = _nb.njit
    prange = _nb.prange
except ImportError:  # pragma: no cover - exercised by a subprocess test
    NUMBA_AVAILABLE = False
    prange = range

    def njit(*args, **_kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# Lower boundary types
FREE_DRAINAGE, NO_FLOW, WATER_TABLE, LIMITED_DRAINAGE = 0, 1, 2, 3
LOWER_BOUNDARIES = {
    "free_drainage": FREE_DRAINAGE,        # unit gradient: q = K(h_bottom)
    "no_flow": NO_FLOW,                    # sealed base
    "water_table": WATER_TABLE,            # fixed water table depth
    "limited_drainage": LIMITED_DRAINAGE,  # free drainage, capped at a base conductivity
}

# Driest head the air can impose on the soil surface (wilting-point scale)
H_AIR_DRY = -150.0

# Entries of the per-column totals array filled by the kernel (depths in m)
(T_RAIN, T_INFILTRATION, T_SOIL_EVAP, T_TRANSPIRATION, T_DRAINAGE, T_LATERAL,
 T_RUNOFF, T_POND, T_LATERAL_NET_IN, T_ERROR, T_SUBSTEPS, T_FAILED) = range(12)
N_TOTALS = 12

# For fine soils (n < 2) the Mualem curve has an infinite slope at saturation,
# which stalls any iterative solver.  K is linear between this head and zero
# (compare the 2 cm air-entry value of Vogel et al. 2001).
H_LINEAR_K = -0.01

_TOL = 1.0e-9       # largest layer water-balance residual per sub-step (m)
_MAX_ITER = 14


@njit(cache=True)
def _hydraulics(h, thr, ths, alpha, n, ks, ell, ss):
    """Return storage, capacity, K and dK/dh at head *h* for one layer."""
    w, cap, k, dk = _van_genuchten(h, thr, ths, alpha, n, ks, ell, ss)
    if H_LINEAR_K < h < 0.0:
        k_edge = _van_genuchten(H_LINEAR_K, thr, ths, alpha, n, ks, ell, ss)[2]
        dk = (ks - k_edge) / (-H_LINEAR_K)
        k = ks + dk * h
    return w, cap, k, dk


@njit(cache=True)
def _van_genuchten(h, thr, ths, alpha, n, ks, ell, ss):
    if h >= 0.0:
        return ths + ss * h, ss, ks, 0.0
    m = 1.0 - 1.0 / n
    ah = -alpha * h
    ahn1 = ah ** (n - 1.0)
    base = 1.0 + ahn1 * ah
    se = base ** (-m)
    # x = 1 - Se^(1/m) = (ah)^n / (1 + (ah)^n), written to keep precision near saturation
    x = ahn1 * ah / base
    xm = x**m
    f = 1.0 - xm
    if x > 0.999:  # very dry: 1 - x^m loses precision, expand about x = 1
        d = 1.0 / base
        f = m * d * (1.0 + 0.5 * (1.0 - m) * d)
    sel = se**ell
    k = ks * sel * f * f
    dse = alpha * (n - 1.0) * ahn1 * se / base  # dSe/dh, positive
    cap = (ths - thr) * dse
    # dx/dh = -alpha * n * ah^(n-1) / base^2
    dx = -alpha * n * ahn1 / (base * base)
    df = -m * (xm / x) * dx if x > 1.0e-300 else 0.0
    dk = ks * (ell * sel / se * dse * f * f + 2.0 * sel * f * df)
    return thr + (ths - thr) * se, cap, k, dk


@njit(cache=True)
def _feddes(h, h1, h2, h3, h4):
    """Feddes et al. (1978) water-stress factor, 0 (no uptake) to 1 (no stress)."""
    if h <= h4:
        return 0.0
    if h < h3:
        return (h - h4) / (h3 - h4)
    if h <= h2 or h2 >= h1:
        return 1.0
    if h < h1:
        return (h1 - h) / (h1 - h2)
    return 0.0


@njit(cache=True)
def advance_column(
    head, dz, thr, ths, alpha, n, ks, ell, ss,
    duration, rain, evap_demand, transp_demand, roots, stress,
    pond0, max_pond, lateral_in, slope_factor,
    lower, lower_value, dt_max, dt_min, dtheta_target, dt_start, totals, open_share=1.0,
):
    """Advance one column by *duration* seconds.

    *head* and *totals* are updated in place.  ``lateral_in`` is a prescribed
    source per layer (m/s of water depth, negative removes water);
    ``slope_factor`` is sin(slope)/length for the hillslope-block drainage
    term.  ``open_share`` is the part of the surface that is not sealed: water
    enters and leaves the soil surface only there.  Returns the last accepted
    sub-step for a warm start.
    """
    nz = head.size
    for i in range(N_TOTALS):
        totals[i] = 0.0
    h = head.copy()
    w0 = np.empty(nz)
    w = np.empty(nz)
    c = np.empty(nz)
    k = np.empty(nz)
    dk = np.empty(nz)
    res = np.empty(nz)
    lo = np.empty(nz)
    di = np.empty(nz)
    up = np.empty(nz)
    uptake = np.empty(nz)
    for i in range(nz):
        w0[i] = _hydraulics(head[i], thr[i], ths[i], alpha[i], n[i], ks[i], ell[i], ss)[0]
    half = 0.5 * dz
    pond = pond0
    left = duration
    dt = min(max(dt_start, dt_min), dt_max)
    k_air = _hydraulics(H_AIR_DRY, thr[0], ths[0], alpha[0], n[0], ks[0], ell[0], ss)[2]

    while left > 1.0e-9 * duration:
        dt = min(dt, left)
        if left - dt < 0.01 * dt:
            dt = left
        # Root uptake from the state at the start of the sub-step
        for i in range(nz):
            uptake[i] = 0.0
            if transp_demand > 0.0 and roots[i] > 0.0:
                want = transp_demand * roots[i] * _feddes(head[i], stress[0], stress[1], stress[2], stress[3])
                wilt = _hydraulics(stress[3], thr[i], ths[i], alpha[i], n[i], ks[i], ell[i], ss)[0]
                uptake[i] = min(want, 0.25 * max(w0[i] - wilt, 0.0) * dz / dt)
        supply = rain + pond / dt
        wanted = supply - evap_demand  # net downward flux the atmosphere asks for

        converged = False
        q_top = 0.0
        q_bot = 0.0
        lat = 0.0
        previous = 1.0e300
        for it in range(_MAX_ITER):
            for i in range(nz):
                w[i], c[i], k[i], dk[i] = _hydraulics(
                    h[i], thr[i], ths[i], alpha[i], n[i], ks[i], ell[i], ss)

            # --- Surface: rain/evaporation demand, limited by the soil ---
            dq_top = 0.0
            kw = 0.5 * (ks[0] + k[0]) * open_share
            limit = kw * ((pond - h[0]) / half + 1.0)
            if wanted >= limit:              # surface saturated: ponding or seepage
                q_top = limit
                dq_top = -kw / half + 0.5 * open_share * dk[0] * ((pond - h[0]) / half + 1.0)
            else:
                q_top = wanted
                if wanted < 0.0:             # drying: soil may not keep up with demand
                    kd = 0.5 * (k_air + k[0]) * open_share
                    lift = min(kd * ((H_AIR_DRY - h[0]) / half + 1.0), 0.0)
                    if wanted < lift:
                        q_top = lift
                        dq_top = -kd / half + 0.5 * open_share * dk[0] * ((H_AIR_DRY - h[0]) / half + 1.0)

            # --- Base ---
            dq_bot = 0.0
            if lower == FREE_DRAINAGE:
                q_bot = k[nz - 1]
                dq_bot = dk[nz - 1]
            elif lower == LIMITED_DRAINAGE:
                q_bot = k[nz - 1]
                dq_bot = dk[nz - 1]
                if q_bot > lower_value:
                    q_bot = lower_value
                    dq_bot = 0.0
            elif lower == WATER_TABLE:       # lower_value = head at the base
                g = (h[nz - 1] - lower_value) / half + 1.0
                q_bot = k[nz - 1] * g
                dq_bot = k[nz - 1] / half + dk[nz - 1] * g
            else:
                q_bot = 0.0

            # --- Layer balances and Jacobian ---
            lat = 0.0
            worst = 0.0
            for i in range(nz):
                side = slope_factor * k[i] * dz
                lat += side
                res[i] = (w[i] - w0[i]) * dz / dt + side + uptake[i] - lateral_in[i]
                di[i] = c[i] * dz / dt + slope_factor * dk[i] * dz
                lo[i] = 0.0
                up[i] = 0.0
            res[0] -= q_top
            di[0] -= dq_top
            res[nz - 1] += q_bot
            di[nz - 1] += dq_bot
            for i in range(nz - 1):
                km = 0.5 * (k[i] + k[i + 1])
                g = (h[i] - h[i + 1]) / dz + 1.0
                q = km * g
                da = km / dz + 0.5 * dk[i] * g        # dq/dh_i
                db = -km / dz + 0.5 * dk[i + 1] * g   # dq/dh_(i+1)
                res[i] += q
                res[i + 1] -= q
                di[i] += da
                up[i] += db
                di[i + 1] -= db
                lo[i + 1] -= da
            for i in range(nz):
                worst = max(worst, abs(res[i]) * dt)
            if not worst < 1.0e200:
                break
            if worst < _TOL:
                converged = True
                break
            if it > 6 and worst > 0.5 * previous and worst > 1.0e-5:
                break                         # not getting anywhere: smaller sub-step
            previous = worst

            # --- Thomas algorithm for the Newton update ---
            ok = True
            for i in range(1, nz):
                if di[i - 1] == 0.0:
                    ok = False
                    break
                f = lo[i] / di[i - 1]
                di[i] -= f * up[i - 1]
                res[i] -= f * res[i - 1]
            if not ok or di[nz - 1] == 0.0:
                break
            step = -res[nz - 1] / di[nz - 1]
            res[nz - 1] = step
            for i in range(nz - 2, -1, -1):
                step = (-res[i] - up[i] * res[i + 1]) / di[i]
                res[i] = step
            for i in range(nz):
                # Keep updates within the range where the curves are meaningful
                cap = 0.5 + 0.8 * abs(h[i])
                h[i] += min(max(res[i], -cap), cap)

        if not converged:
            for i in range(nz):
                h[i] = head[i]
            if dt <= dt_min * 1.0001:
                totals[T_FAILED] = 1.0
                break
            dt = max(dt * 0.25, dt_min)
            continue

        # --- Accept the sub-step ---
        change = 0.0
        err = 0.0
        taken = 0.0
        added = 0.0
        for i in range(nz):
            change = max(change, abs(w[i] - w0[i]))
            err += res[i] * dt
            taken += uptake[i] * dt
            added += lateral_in[i] * dt
            head[i] = h[i]
            w0[i] = w[i]
        # Evaporation is met in full while the surface is wet; when the soil
        # limits it, only what the soil delivers evaporates
        evap = evap_demand
        if wanted < 0.0 and q_top > wanted:
            evap = supply - q_top
        pond = pond + (rain - evap - q_top) * dt
        if pond < 1.0e-15:
            pond = 0.0
        if pond > max_pond:
            totals[T_RUNOFF] += pond - max_pond
            pond = max_pond
        totals[T_RAIN] += rain * dt
        totals[T_INFILTRATION] += (q_top + evap) * dt
        totals[T_SOIL_EVAP] += evap * dt
        totals[T_TRANSPIRATION] += taken
        totals[T_DRAINAGE] += q_bot * dt
        totals[T_LATERAL] += lat * dt
        totals[T_LATERAL_NET_IN] += added
        totals[T_ERROR] += err
        totals[T_SUBSTEPS] += 1.0
        left -= dt
        grow = 1.5 if it <= 4 else (1.0 if it <= 8 else 0.6)
        if change > 0.0:
            grow = min(grow, max(dtheta_target / change, 0.3))
        dt = min(max(dt * grow, dt_min), dt_max)

    totals[T_POND] = pond
    return dt


@njit(parallel=True, cache=True)
def advance_cells(
    cells, heads, dz, thr, ths, alpha, n, ks, ell, ss,
    duration, rain, evap_demand, transp_demand, roots, stress,
    ponds, max_pond, lateral_in, slope_factor,
    lower, lower_value, dt_max, dt_min, dtheta_target, dt_start, totals, open_share,
):
    """Run :func:`advance_column` for many independent cells in parallel."""
    for j in prange(cells.size):
        c = cells[j]
        dt_start[c] = advance_column(
            heads[c], dz, thr[c], ths[c], alpha[c], n[c], ks[c], ell[c], ss,
            duration, rain[c], evap_demand[c], transp_demand[c], roots[c], stress[c],
            ponds[c], max_pond, lateral_in[c], slope_factor[c],
            lower, lower_value, dt_max, dt_min, dtheta_target, dt_start[c], totals[c], open_share[c])


# ---------------------------------------------------------------------------
# Friendly wrapper for a single column
# ---------------------------------------------------------------------------

def layer_centres(nz: int, dz_m: float) -> np.ndarray:
    return (np.arange(nz, dtype=float) + 0.5) * dz_m


def root_fractions(nz: int, dz_m: float, rooting_depth_m: float) -> np.ndarray:
    """Share of roots in each layer: density falls linearly to zero at the
    rooting depth (Prasad 1988).  Sums to 1; roots below the column base are
    reassigned to the layers above."""
    if rooting_depth_m <= 0.0:
        return np.zeros(nz)
    x = np.minimum(np.arange(nz + 1) * dz_m / rooting_depth_m, 1.0)
    share = np.diff(2.0 * x - x**2)
    return share / share.sum()


def water_table_depth(head: np.ndarray, dz_m: float) -> float:
    """Depth (m) of the water table standing on the column base, NaN if the
    base is unsaturated."""
    if head[-1] < 0.0:
        return math.nan
    i = len(head) - 1
    while i > 0 and head[i - 1] >= 0.0:
        i -= 1
    return max((i + 0.5) * dz_m - float(head[i]), 0.0)


@dataclass
class ColumnStep:
    """Result of one forcing step.  Depths are in metres over the step."""

    head_m: np.ndarray
    ponded_m: float
    rain_m: float
    infiltration_m: float       # net water entering the soil surface (negative: seepage)
    soil_evaporation_m: float
    transpiration_m: float
    drainage_m: float
    lateral_out_m: float        # hillslope-block drainage
    runoff_m: float
    balance_error_m: float
    substeps: int


def advance(
    head_m: np.ndarray,
    soil,
    dz_m: float,
    duration_s: float,
    rain_m_per_s: float = 0.0,
    soil_evaporation_demand_m_per_s: float = 0.0,
    transpiration_demand_m_per_s: float = 0.0,
    root_share: Optional[np.ndarray] = None,
    stress_heads_m: tuple = (-0.1, -0.25, -5.0, -150.0),
    ponded_m: float = 0.0,
    max_ponding_m: float = 0.0,
    lateral_in_m_per_s: Optional[np.ndarray] = None,
    slope_factor_per_m: float = 0.0,
    lower_boundary: str = "free_drainage",
    lower_value: float = 0.0,
    max_substep_s: float = 900.0,
    min_substep_s: float = 1.0e-3,
    dtheta_target: float = 0.01,
    specific_storage_per_m: float = 1.0e-4,
    first_substep_s: float = 10.0,
    open_share: float = 1.0,
) -> ColumnStep:
    """Advance one soil column.  *soil* is a ``SoilProperties``; its fields may
    be scalars or per-layer arrays.  Raises ``RuntimeError`` if the solver
    cannot converge at the smallest sub-step."""
    head = np.array(head_m, dtype=float)
    nz = head.size
    p = [np.array(np.broadcast_to(v, (nz,)), dtype=float) for v in (
        soil.theta_r, soil.theta_s, soil.alpha_per_m, soil.n, soil.ks_m_per_s, soil.pore_connectivity)]
    totals = np.zeros(N_TOTALS)
    lateral = np.zeros(nz) if lateral_in_m_per_s is None else np.array(lateral_in_m_per_s, dtype=float)
    roots = np.zeros(nz) if root_share is None else np.array(root_share, dtype=float)
    advance_column(
        head, float(dz_m), *p, float(specific_storage_per_m), float(duration_s), float(rain_m_per_s),
        float(soil_evaporation_demand_m_per_s), float(transpiration_demand_m_per_s), roots,
        np.array(stress_heads_m, dtype=float), float(ponded_m), float(max_ponding_m), lateral,
        float(slope_factor_per_m), LOWER_BOUNDARIES[lower_boundary], float(lower_value),
        float(max_substep_s), float(min_substep_s), float(dtheta_target), float(first_substep_s), totals,
        float(open_share))
    if totals[T_FAILED]:
        raise RuntimeError(
            "The soil solver did not converge. Check the soil properties, or use thinner layers.")
    return ColumnStep(
        head_m=head, ponded_m=float(totals[T_POND]), rain_m=float(totals[T_RAIN]),
        infiltration_m=float(totals[T_INFILTRATION]), soil_evaporation_m=float(totals[T_SOIL_EVAP]),
        transpiration_m=float(totals[T_TRANSPIRATION]), drainage_m=float(totals[T_DRAINAGE]),
        lateral_out_m=float(totals[T_LATERAL]), runoff_m=float(totals[T_RUNOFF]),
        balance_error_m=float(totals[T_ERROR]), substeps=int(totals[T_SUBSTEPS]))


def storage_m(head_m: np.ndarray, soil, dz_m: float, specific_storage_per_m: float = 1.0e-4) -> float:
    """Water stored in the column (m), including elastic storage under pressure."""
    nz = len(head_m)
    p = [np.array(np.broadcast_to(v, (nz,)), dtype=float) for v in (
        soil.theta_r, soil.theta_s, soil.alpha_per_m, soil.n, soil.ks_m_per_s, soil.pore_connectivity)]
    return float(sum(_hydraulics(float(head_m[i]), *(float(v[i]) for v in p), specific_storage_per_m)[0]
                     for i in range(nz)) * dz_m)
