#!/usr/bin/env python3
"""thetaFlow 2-D spatial simulation.

Each grid cell is a 1-D Richards-equation soil column (:mod:`richards`).
Cells exchange water by overland flow (FD8 directions, Darcy–Weisbach speed)
and by lateral flow along the water table.  Optionally, water draining through
the column base feeds a groundwater store, and a stream channel collects
overland, lateral and groundwater flow and routes it to gauges.

Usage
-----
python simulate_spatial.py \\
    --dem dem.tif \\
    --landcover landcover.tif \\
    --soilmap soilmap.tif \\
    --forcing forcing.csv \\
    --config spatial_config_example.json \\
    --output-dir outputs_2d/

Add ``--outlet X Y`` (map coordinates) to simulate the catchment above a point
with a stream channel.  For gridded forcing use ``--forcing-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

import catchment
import land_surface
import richards
from catchment import ChannelConfig, GroundwaterConfig
from simulate_soil_column import (
    ColumnConfig,
    SimulationConfig,
    SoilProperties,
    VegetationType,
    VEGETATION_LIBRARY,
    build_column_geometry,
    _process_forcing_df,
)
from spatial_utils import (
    compute_fd8_weights,
    compute_slope_grid,
    build_friction_factor_grid,
    build_depression_storage_grid,
    read_uniform_forcing,
    route_surface_water,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

def _default_simulation() -> SimulationConfig:
    """Spatial default: a slowly permeable base, so water tables can form."""
    return SimulationConfig(
        initial_head_m=-1.0, lower_boundary="limited_drainage", base_conductivity_m_per_s=1.0e-8)


@dataclass
class SpatialConfig:
    """Configuration for a spatial simulation run."""

    cell_size_m: float = 50.0
    column: ColumnConfig = field(default_factory=lambda: ColumnConfig(nz=50, dz_m=0.02))
    simulation: SimulationConfig = field(default_factory=_default_simulation)
    fd8_exponent: float = 1.1
    darcy_weisbach_f_overrides: dict[str, float] = field(default_factory=dict)
    # Microtopographic depression storage (m): surface water must exceed this
    # depth before it can run off a cell.  Used for vegetation types without a
    # ``depression_storage_m`` entry; per-name overrides take precedence.
    depression_storage_m: float = 0.0
    depression_storage_overrides: dict[str, float] = field(default_factory=dict)
    save_npy_arrays: bool = True
    snapshot_interval_steps: int = 0
    animation_fps: int = 4
    quiver_stride: int = 2
    # Lateral over vertical saturated conductivity (soil structure, pipes, drains)
    lateral_ks_multiplier: float = 1.0
    # Longest time between lateral exchanges.  Hourly exchange loses about 15 %
    # of the seepage to streams; 15 minutes keeps the error to a few per cent
    lateral_step_seconds: float = 900.0
    groundwater: GroundwaterConfig = field(default_factory=GroundwaterConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)


def _from_dict(cls, raw: dict, defaults=None):
    """Build a config dataclass from JSON, ignoring ``_comment`` keys and
    rejecting unknown ones."""
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {', '.join(unknown)}")
    base = {f.name: getattr(defaults, f.name) for f in fields(cls)} if defaults is not None else {}
    return cls(**{**base, **raw})


def load_spatial_config(config_path: Path) -> SpatialConfig:
    with Path(config_path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    col = raw.get("column", {})
    out = raw.get("output", {})
    return SpatialConfig(
        cell_size_m=float(raw.get("cell_size_m", 50.0)),
        column=ColumnConfig(nz=int(col.get("nz", 50)), dz_m=float(col.get("dz_m", 0.02))),
        simulation=_from_dict(SimulationConfig, raw.get("simulation", {}), _default_simulation()),
        fd8_exponent=float(raw.get("fd8_exponent", 1.1)),
        darcy_weisbach_f_overrides=raw.get("darcy_weisbach_f_overrides", {}),
        depression_storage_m=float(raw.get("depression_storage_m", 0.0)),
        depression_storage_overrides=raw.get("depression_storage_overrides", {}),
        save_npy_arrays=bool(out.get("save_npy_arrays", True)),
        snapshot_interval_steps=int(out.get("snapshot_interval_steps", 1)),
        animation_fps=int(out.get("animation_fps", 4)),
        quiver_stride=int(out.get("quiver_stride", 2)),
        lateral_ks_multiplier=float(raw.get("lateral_ks_multiplier", 1.0)),
        lateral_step_seconds=float(raw.get("lateral_step_seconds", 900.0)),
        groundwater=_from_dict(GroundwaterConfig, raw.get("groundwater", {})),
        channel=_from_dict(ChannelConfig, raw.get("channel", {})),
    )


# ---------------------------------------------------------------------------
# Synthetic test-data generator
# ---------------------------------------------------------------------------

def _generate_synthetic_dem(nrows: int = 20, ncols: int = 20, cell_size: float = 50.0) -> np.ndarray:
    """Generate a simple synthetic hillslope DEM for testing."""
    x = np.linspace(0, 1, ncols)
    y = np.linspace(0, 1, nrows)
    XX, YY = np.meshgrid(x, y)
    dem = 100.0 + 50.0 * (1.0 - XX) + 10.0 * np.sin(np.pi * YY) + \
          np.random.default_rng(42).normal(0, 0.5, (nrows, ncols))
    return dem


# ---------------------------------------------------------------------------
# Main simulation driver
# ---------------------------------------------------------------------------

def run_spatial_simulation(
    dem: np.ndarray,
    landcover_codes: Optional[np.ndarray],
    soil_codes: Optional[np.ndarray],
    veg_json_path: "Path | dict",
    soil_types_json_path: Optional[Path],
    code_to_veg_name: dict[int, str],
    forcing_uniform: Optional[pd.DataFrame],
    forcing_gridded: Optional[list[dict]],
    cfg: SpatialConfig,
    output_dir: Path,
    n_workers: int = 1,
    use_gpu: bool = False,
    soil_list_override: Optional[list[SoilProperties]] = None,
    default_vegetation: Optional[str] = None,
    active_mask: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int, int], bool]] = None,
    render_animations: bool = True,
    depression_storage_grid: Optional[np.ndarray] = None,
    sealed_fraction_grid: Optional[np.ndarray] = None,
    outlet: Optional[tuple[int, int]] = None,
    gauges: Optional[dict[str, tuple[int, int]]] = None,
    drainage_dem: Optional[np.ndarray] = None,
    initial_state: Optional[dict] = None,
    keep_step_grids: bool = True,
    verbose: bool = True,
) -> dict[str, object]:
    """Run the 2-D spatial simulation.

    Parameters
    ----------
    dem : (nrows, ncols) elevation array in metres
    landcover_codes : (nrows, ncols) integer land-cover codes (or None)
    soil_codes : (nrows, ncols) integer soil-type codes (or None)
    veg_json_path : path to vegetation_types.json, or an equivalent dict
    soil_types_json_path : path to soil_types.json (or None → uniform soil)
    code_to_veg_name : {integer code → vegetation name string}
    forcing_uniform : uniform DataFrame (None if using gridded forcing)
    forcing_gridded : list of per-step dicts (None if using uniform forcing)
    cfg : SpatialConfig
    output_dir : directory for outputs
    n_workers : number of threads for the soil columns
    use_gpu : no longer supported; ``True`` raises ``ValueError``
    soil_list_override : optional per-cell soil properties (row-major, one
        entry per cell).  Fields may be per-layer arrays for soil properties
        that vary with depth.  Replaces the soil map / default loam.
    default_vegetation : vegetation name used for cells whose land-cover code
        is unmapped or nodata, and for every cell when no land-cover grid is
        given (``None`` keeps the previous behaviour: grass without a land-cover
        grid, no vegetation for unmapped codes)
    active_mask : optional (nrows, ncols) bool array; cells outside the mask
        (e.g. DEM NoData) are not simulated and any overland water reaching
        them leaves the domain
    progress_callback : called as ``progress_callback(step, n_steps)`` after
        each forcing step; returning ``False`` cancels the run
    render_animations : render MP4 animations / snapshots from saved arrays
    depression_storage_grid : optional (nrows, ncols) microtopographic
        depression storage (m); replaces the values derived from vegetation
        types and ``cfg.depression_storage_m`` except where NaN
    sealed_fraction_grid : optional (nrows, ncols) share of each cell covered
        by roofs and roads (0-1); replaces the vegetation-type values except
        where NaN
    outlet : (row, column) of the catchment outlet.  Every active cell must drain
        to it, and no water crosses the other edges.  Needs ``cfg.channel``
    gauges : {name: (row, column)} stream cells whose discharge is recorded
        (the outlet is always recorded as ``"outlet"``)
    drainage_dem : elevations used for the stream network only, e.g. with
        valleys burned in; default *dem*
    initial_state : ``result["state"]`` of an earlier run, to continue from it
    keep_step_grids : keep ``theta_mean_steps`` (memory heavy for long runs)
    verbose : print one line per step

    Surface water is routed over the water surface (DEM + depth), so
    depressions fill and spill.  Water ponded on a cell, whether held in
    depression storage or arriving as run-on from upslope, evaporates at PET
    (reducing the PET left for the soil and vegetation) and the rest is
    offered for infiltration at the next timestep.

    Returns
    -------
    dict with keys ``theta_mean_final`` (nrows, ncols), ``theta_layers_final``
    (nrows, ncols, nz), ``theta_mean_steps`` (n_steps, nrows, ncols),
    ``max_flow_depth_m``, ``final_flow_depth_m``, ``cumulative_runoff_mm``
    (rainfall and saturation excess generated on each cell),
    ``cumulative_runon_infiltration_mm`` (ponded / run-on water that
    infiltrated), ``cumulative_pond_evaporation_mm`` (ponded water
    evaporated), ``cumulative_interception_mm`` (evaporated from wet leaves),
    ``cumulative_sealed_runoff_mm``, ``sealed_fraction``, ``cumulative_lateral_out_mm``, ``depression_storage_m`` (nrows, ncols),
    ``diagnostics`` (DataFrame), ``timestamps`` (list),
    ``depth_m`` (nz,), ``n_steps`` and ``cancelled``.  Also
    ``water_table_depth_m`` (NaN where the column base is unsaturated),
    ``discharge_m3_s`` ({gauge: array of step means}) and ``state``.
    """
    if use_gpu:
        raise ValueError(
            "The GPU path has been removed: it used one soil for every cell, ignored "
            "vegetation and gave different results from the CPU model."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nrows, ncols = dem.shape
    ncells = nrows * ncols
    cell_size = cfg.cell_size_m

    if active_mask is None:
        active_mask = np.ones((nrows, ncols), dtype=bool)
    active_mask = np.asarray(active_mask, dtype=bool)
    active_flat = active_mask.ravel()
    active_idx = [int(i) for i in np.flatnonzero(active_flat)]
    n_active = max(len(active_idx), 1)

    print(
        f"Grid: {nrows} × {ncols} = {ncells} cells ({len(active_idx)} active)  |  "
        f"cell size: {cell_size} m"
    )

    # -----------------------------------------------------------------------
    # Derived terrain fields
    # -----------------------------------------------------------------------
    # Handle DEM nodata (NaNs) before computing derivatives
    dem_clean = np.nan_to_num(dem, nan=np.nanmean(dem) if not np.all(np.isnan(dem)) else 0.0)
    slope_grid = compute_slope_grid(dem_clean, cell_size)
    slope_grid = np.maximum(slope_grid, 1.0e-4)  # avoid perfectly flat cells
    fd8_weights = compute_fd8_weights(dem_clean, cell_size, exponent=cfg.fd8_exponent)

    # Zero out routing weights for nodata cells to ensure they don't participate
    nodata_mask = np.isnan(dem)
    fd8_weights[nodata_mask] = 0.0
    # Normalise again if we zeroed any weights
    total = fd8_weights.sum(axis=2, keepdims=True)
    fd8_weights /= np.where(total <= 0.0, 1.0, total)

    # -----------------------------------------------------------------------
    # Load soil properties per cell
    # -----------------------------------------------------------------------
    if soil_list_override is not None:
        if len(soil_list_override) != ncells:
            raise ValueError(
                f"soil_list_override has {len(soil_list_override)} entries; expected {ncells}."
            )
        soil_list: list[Optional[SoilProperties]] = list(soil_list_override)
    elif soil_types_json_path is not None and soil_codes is not None:
        from spatial_utils import load_soil_map
        soil_grid = load_soil_map(soil_codes, soil_types_json_path)
        # Flatten to 1-D list
        soil_list = [
            soil_grid[r][c] for r in range(nrows) for c in range(ncols)
        ]
    else:
        # Default: use a loam
        default_soil = SoilProperties(
            theta_r=0.078, theta_s=0.43, alpha_per_m=3.6, n=1.56,
            ks_m_per_s=2.89e-6, pore_connectivity=0.5,
        )
        soil_list = [default_soil] * ncells

    # Cells with no mapped soil fall back to the first available soil
    fallback_soil = next((sp for sp in soil_list if sp is not None), None)
    if fallback_soil is None:
        raise ValueError("No valid soil properties for any cell.")

    # -----------------------------------------------------------------------
    # Load vegetation per cell
    # -----------------------------------------------------------------------
    if landcover_codes is not None:
        from spatial_utils import load_vegetation_map
        veg_grid = load_vegetation_map(
            landcover_codes, veg_json_path, code_to_veg_name, default_name=default_vegetation
        )
        veg_list: list[Optional[VegetationType]] = [
            veg_grid[r][c] for r in range(nrows) for c in range(ncols)
        ]
    else:
        if default_vegetation is not None:
            from spatial_utils import load_vegetation_types
            default_veg = load_vegetation_types(veg_json_path).get(default_vegetation)
        else:
            default_veg = VEGETATION_LIBRARY.get("grass")
        veg_list = [default_veg] * ncells

    # -----------------------------------------------------------------------
    # Friction factor grid
    # -----------------------------------------------------------------------
    if landcover_codes is not None:
        f_grid = build_friction_factor_grid(
            landcover_codes, veg_json_path, code_to_veg_name,
            overrides=cfg.darcy_weisbach_f_overrides if cfg.darcy_weisbach_f_overrides else None,
            default_name=default_vegetation,
        )
    elif default_vegetation is not None:
        f_grid = build_friction_factor_grid(
            np.zeros((nrows, ncols), dtype=np.int32), veg_json_path, {},
            overrides=cfg.darcy_weisbach_f_overrides if cfg.darcy_weisbach_f_overrides else None,
            default_name=default_vegetation,
        )
    else:
        f_grid = np.full((nrows, ncols), 0.5)

    # -----------------------------------------------------------------------
    # Microtopographic depression storage grid
    # -----------------------------------------------------------------------
    ds_overrides = cfg.depression_storage_overrides or None
    if landcover_codes is not None:
        ds_grid = build_depression_storage_grid(
            landcover_codes, veg_json_path, code_to_veg_name,
            fallback_m=cfg.depression_storage_m, overrides=ds_overrides,
            default_name=default_vegetation,
        )
    elif default_vegetation is not None:
        ds_grid = build_depression_storage_grid(
            np.zeros((nrows, ncols), dtype=np.int32), veg_json_path, {},
            fallback_m=cfg.depression_storage_m, overrides=ds_overrides,
            default_name=default_vegetation,
        )
    else:
        ds_grid = np.full((nrows, ncols), cfg.depression_storage_m)
    if depression_storage_grid is not None:
        ds_user = np.asarray(depression_storage_grid, dtype=float)
        if ds_user.shape != (nrows, ncols):
            raise ValueError(
                f"depression_storage_grid has shape {ds_user.shape}; expected {(nrows, ncols)}."
            )
        # NaN cells keep the vegetation-derived value
        ds_grid = np.where(np.isfinite(ds_user), ds_user, ds_grid)
    ds_grid = np.maximum(ds_grid, 0.0)

    # -----------------------------------------------------------------------
    # Initialise state arrays
    # -----------------------------------------------------------------------
    col = cfg.column
    base_sim = cfg.simulation
    _, depth_m = build_column_geometry(col.nz, col.dz_m)

    nz, dz = col.nz, col.dz_m
    lower = richards.LOWER_BOUNDARIES.get(base_sim.lower_boundary, -1)
    lower_value = float(base_sim.boundary_value(nz * dz))
    soils = [np.empty((ncells, nz)) for _ in range(6)]
    for idx in range(ncells):
        sp = soil_list[idx] or fallback_soil
        for arr, value in zip(soils, (sp.theta_r, sp.theta_s, sp.alpha_per_m, sp.n,
                                      sp.ks_m_per_s, sp.pore_connectivity)):
            arr[idx] = value
    theta_r, theta_s, alpha, vg_n, ks, pore = soils

    # Leaves, sealed ground, root shares and stress heads
    land = land_surface.LandSurface(veg_list, base_sim, sealed_fraction_grid)
    open_share = land.open_share
    roots = np.zeros((ncells, nz))
    stress = np.empty((ncells, 4))
    no_plant = VegetationType("", 0.0)
    root_cache: dict[float, np.ndarray] = {}
    for idx in range(ncells):
        veg = veg_list[idx] or no_plant
        depth = veg.rooting_depth_m
        if depth not in root_cache:
            root_cache[depth] = richards.root_fractions(nz, dz, depth)
        roots[idx] = root_cache[depth]
        stress[idx] = veg.stress_heads_m

    # -----------------------------------------------------------------------
    # Stream channel and groundwater
    # -----------------------------------------------------------------------
    gauges = dict(gauges or {})
    channel: Optional[catchment.Channel] = None
    if cfg.channel.enabled:
        channel = catchment.Channel(
            dem_clean if drainage_dem is None else np.asarray(drainage_dem, float),
            active_mask, cell_size, cfg.channel, outlet)
        if outlet is not None:
            gauges.setdefault("outlet", tuple(outlet))
    elif outlet is not None or gauges:
        raise ValueError("outlet and gauges need the stream channel: set cfg.channel.enabled = True.")
    gauge_reach = {name: channel.reach_at(rc) for name, rc in gauges.items()} if channel else {}
    channel_mask = channel.mask if channel else np.zeros((nrows, ncols), bool)
    discharge: dict[str, list[float]] = {name: [] for name in gauges}

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------
    head_grid = np.tile(base_sim.initial_heads(depth_m), (ncells, 1))
    flow_depth = np.zeros((nrows, ncols), dtype=float)
    gw_storage = np.full(ncells, cfg.groundwater.initial_storage_mm / 1000.0) * active_flat
    if initial_state is not None:
        head_grid[:] = initial_state["head_m"]
        flow_depth[:] = initial_state["flow_depth_m"]
        gw_storage[:] = initial_state["groundwater_m"]
        if channel is not None and initial_state.get("channel_m3") is not None:
            channel.volume[:] = initial_state["channel_m3"]
        for store, key in ((land.canopy_store, "leaf_m"), (land.sealed_store, "sealed_m")):
            if initial_state.get(key) is not None:   # older states do not have these
                store[:] = initial_state[key]
    theta_grid = np.empty((ncells, nz))
    catchment.moisture(head_grid, theta_r, theta_s, alpha, vg_n, theta_grid)

    # Work arrays
    totals = np.zeros((ncells, richards.N_TOTALS))
    next_dt = np.full(ncells, 10.0)
    if initial_state is not None and initial_state.get("substep_s") is not None:
        next_dt[:] = initial_state["substep_s"]
    lateral_out = np.zeros(ncells)
    lateral_in = np.zeros(ncells)
    seepage = np.zeros(ncells)
    step_sums = {k: np.zeros(ncells) for k in (
        "lateral_out", "to_channel", "seepage", "pond_evap", "aet", "drainage")}
    lateral_to_channel = np.zeros(ncells)
    active_cells = np.array(active_idx, dtype=np.int64)
    zeros = np.zeros(ncells)
    no_source = np.zeros((ncells, nz))
    z_flat = dem_clean.ravel()
    stage_depth = np.full(ncells, cfg.channel.bed_depth_m)
    cell_area = cell_size**2
    if richards.NUMBA_AVAILABLE:
        import numba
        numba.set_num_threads(max(1, min(int(n_workers), numba.config.NUMBA_NUM_THREADS)))
    else:
        print("Note: Numba is not installed, so this run will be slow. "
              "Install it with: pip install numba")

    def _soil_storage() -> float:
        """Domain-mean soil water (m), including storage under pressure."""
        water = theta_grid + base_sim.specific_storage_per_m * np.maximum(head_grid, 0.0)
        return float(water[active_flat].sum()) * dz / n_active

    def _channel_storage() -> float:
        return float(channel.volume.sum()) / cell_area / n_active if channel else 0.0

    # -----------------------------------------------------------------------
    # Forcing iterator
    # -----------------------------------------------------------------------
    if forcing_uniform is not None:
        n_steps_total = len(forcing_uniform)
    else:
        n_steps_total = len(forcing_gridded)  # type: ignore[arg-type]

    def _forcing_steps():
        if forcing_uniform is not None:
            for _, row in forcing_uniform.iterrows():
                yield (
                    float(row["dt_seconds"]),
                    np.full((nrows, ncols), float(row["rainfall_mm_h"])),
                    np.full((nrows, ncols), float(row["pet_mm_h"])),
                    row.get("timestamp", pd.NaT),
                )
        else:
            for rec in forcing_gridded:  # type: ignore[union-attr]
                yield (
                    float(rec["dt_seconds"]),
                    rec["rainfall_grid"].reshape(nrows, ncols),
                    rec["pet_grid"].reshape(nrows, ncols),
                    rec.get("timestamp", pd.NaT),
                )

    # -----------------------------------------------------------------------
    # Main timestep loop
    # -----------------------------------------------------------------------
    diag_rows: list[dict] = []
    step = 0
    t_elapsed = 0.0
    cancelled = False

    # Accumulated result grids
    theta_mean_steps: list[np.ndarray] = []
    timestamps: list[object] = []
    max_flow_depth = np.zeros((nrows, ncols))
    cum_runoff_m = np.zeros((nrows, ncols))
    cum_lateral_m = np.zeros((nrows, ncols))
    cum_runon_inf_m = np.zeros((nrows, ncols))
    cum_pond_evap_m = np.zeros((nrows, ncols))
    cum_interception_m = np.zeros((nrows, ncols))
    cum_sealed_runoff_m = np.zeros((nrows, ncols))

    print("Starting simulation…")
    t_wall_start = time.monotonic()

    mm = 1000.0
    soil_storage = _soil_storage()
    for dt_s, rain_grid, pet_grid, timestamp in _forcing_steps():
        step_start = time.monotonic()
        storage_before = {
            "soil": soil_storage, "surface": float(flow_depth[active_mask].mean()),
            "groundwater": float(gw_storage[active_flat].mean()), "channel": _channel_storage(),
            "leaf": float(land.canopy_store[active_flat].mean()),
            "sealed": float(land.sealed_store[active_flat].mean())}

        pet_rate = np.where(active_mask, np.maximum(pet_grid, 0.0), 0.0).ravel() / 1000.0 / 3600.0
        rain_rate = np.where(active_mask, np.maximum(rain_grid, 0.0), 0.0).ravel() / 1000.0 / 3600.0

        # --- 0. Leaves and sealed ground take their share of the rain first ---
        top = land.step(rain_rate, pet_rate, dt_s)
        ground_rain = top.ground_rain_m / dt_s
        pond = flow_depth.ravel().copy()
        for total in step_sums.values():
            total[:] = 0.0

        # Water tables respond quickly near streams, so lateral flow and the soil
        # columns take turns in shorter steps whenever a water table is present
        has_water_table = bool((head_grid[active_flat, -1] > -0.5 * dz).any())
        turns = int(np.ceil(dt_s / cfg.lateral_step_seconds - 1.0e-9)) if has_water_table else 1
        turn_s = dt_s / max(turns, 1)
        for _ in range(max(turns, 1)):
            # --- 1. Lateral flow; what no longer fits in a column comes out on the surface ---
            settled = catchment.lateral_flow(
                head_grid, z_flat, theta_r, theta_s, alpha, vg_n, ks, float(base_sim.specific_storage_per_m),
                dz, float(cfg.lateral_ks_multiplier), active_flat, channel_mask.ravel(), stage_depth,
                nrows, ncols, float(cell_size), float(turn_s), lateral_out, lateral_to_channel, lateral_in,
                seepage)
            if not settled:
                warnings.warn(f"Lateral flow did not fully settle at step {step}; water is still conserved.")
            pond += seepage

            # --- 2. Standing water evaporates first; the rest of PET acts on soil and plants ---
            pond_evap = np.minimum(pond, top.open_demand * turn_s)
            pond -= pond_evap
            demand = np.maximum(top.open_demand - pond_evap / turn_s, 0.0)

            # --- 3. Soil columns; standing water can infiltrate through the step ---
            richards.advance_cells(
                active_cells, head_grid, dz, theta_r, theta_s, alpha, vg_n, ks, pore,
                float(base_sim.specific_storage_per_m), float(turn_s), ground_rain,
                demand * top.soil_factor, demand * top.plant_factor, roots, stress,
                pond, 1.0e9, no_source, zeros,
                lower, lower_value, float(base_sim.max_substep_seconds), float(base_sim.min_substep_seconds),
                float(base_sim.max_dtheta_per_substep), next_dt, totals, open_share)
            failed = np.flatnonzero(totals[:, richards.T_FAILED] * active_flat)
            if failed.size:
                r, c = divmod(int(failed[0]), ncols)
                raise RuntimeError(
                    f"The soil solver did not converge in {failed.size} cell(s) at step {step}, first at "
                    f"row {r}, column {c}. Check the soil properties there, or use thinner layers.")
            pond = np.where(active_flat, totals[:, richards.T_POND], 0.0)
            step_sums["lateral_out"] += lateral_out
            step_sums["to_channel"] += lateral_to_channel
            step_sums["seepage"] += seepage
            step_sums["pond_evap"] += pond_evap
            step_sums["aet"] += totals[:, richards.T_SOIL_EVAP] + totals[:, richards.T_TRANSPIRATION]
            step_sums["drainage"] += totals[:, richards.T_DRAINAGE]
        catchment.moisture(head_grid, theta_r, theta_s, alpha, vg_n, theta_grid)

        lateral_out_m, to_channel_m, seepage_m, pond_evap_m, aet_m, drainage_m = (
            step_sums[k].reshape(nrows, ncols)
            for k in ("lateral_out", "to_channel", "seepage", "pond_evap", "aet", "drainage"))

        # --- 4. Overland flow ---
        # Standing water is taken to infiltrate first.  What is left of it stays
        # on the surface; the rest is new runoff, supplied evenly over the step.
        surface_water = pond.reshape(nrows, ncols)
        rain_m = rain_rate.reshape(nrows, ncols) * dt_s
        interception_m, sealed_evap_m, sealed_runoff_m, storm_drain_m = (
            a.reshape(nrows, ncols) for a in (
                top.interception_evaporation_m, top.sealed_evaporation_m, top.sealed_runoff_m, top.storm_drain_m))
        infiltrated_m = flow_depth + top.ground_rain_m.reshape(nrows, ncols) + seepage_m - pond_evap_m - surface_water
        standing_m = np.maximum(flow_depth - pond_evap_m, 0.0)
        runon_infiltrated_m = np.clip(infiltrated_m, 0.0, standing_m)
        surface_start = np.minimum(standing_m - runon_infiltrated_m, surface_water)
        # Runoff from roofs and roads joins here; it can soak in further downhill
        surface_water = surface_water + sealed_runoff_m
        runoff_grid = (surface_water - surface_start) / dt_s
        surface_before = float(surface_water.sum())
        flow_depth, vx, vy, captured_m = route_surface_water(
            surface_start, runoff_grid, slope_grid, f_grid, fd8_weights, cell_size, dt_s,
            dem=dem_clean, depression_storage_m=ds_grid, active_mask=active_mask,
            fd8_exponent=cfg.fd8_exponent, channel_mask=channel_mask, closed_boundary=outlet is not None)
        outflow_m = surface_before - float(flow_depth.sum()) - float(captured_m.sum())

        # --- 5. Groundwater ---
        if cfg.groundwater.enabled:
            gw_storage, baseflow = catchment.drain_groundwater(
                gw_storage, drainage_m.ravel(), dt_s, cfg.groundwater.residence_days)
        else:
            baseflow = zeros

        # --- 6. Stream channel ---
        channel_out_m3 = 0.0
        lost_baseflow_m = float(baseflow.sum())
        lost_drains_m = float(top.storm_drain_m.sum())
        if channel is not None:
            to_reach = (captured_m + to_channel_m).ravel() * cell_area
            inflow = to_reach[channel.cells].copy()
            linked = channel.drains_to >= 0
            np.add.at(inflow, channel.drains_to[linked],
                      (baseflow + top.storm_drain_m)[linked] * cell_area)
            lost_baseflow_m = float(baseflow[~linked].sum())
            lost_drains_m = float(top.storm_drain_m[~linked].sum())
            channel_out_m3 = channel.route(inflow, dt_s)
            for name, reach in gauge_reach.items():
                discharge[name].append(float(channel.discharge[reach]))

        # --- 7. Record diagnostics ---
        theta_mean_grid = theta_grid.mean(axis=1).reshape(nrows, ncols)
        t_elapsed += dt_s
        soil_storage = _soil_storage()
        mean = lambda grid: float(grid[active_mask].mean())  # noqa: E731
        # Domain-mean water balance for the step (mm)
        balance = {
            "rainfall_mm": mean(rain_m) * mm,
            "soil_et_mm": mean(aet_m) * mm,
            "pond_evaporation_mm": mean(pond_evap_m) * mm,
            "interception_mm": mean(interception_m) * mm,
            "sealed_evaporation_mm": mean(sealed_evap_m) * mm,
            "surface_outflow_mm": outflow_m / n_active * mm,
            "channel_outflow_mm": channel_out_m3 / cell_area / n_active * mm,
            "drainage_mm": mean(drainage_m) * mm,
            "groundwater_outflow_mm": lost_baseflow_m / n_active * mm,
            "storm_drain_outflow_mm": lost_drains_m / n_active * mm,
            "soil_storage_change_mm": (soil_storage - storage_before["soil"]) * mm,
            "surface_storage_change_mm": (mean(flow_depth) - storage_before["surface"]) * mm,
            "groundwater_storage_change_mm": (
                float(gw_storage[active_flat].mean()) - storage_before["groundwater"]) * mm,
            "channel_storage_change_mm": (_channel_storage() - storage_before["channel"]) * mm,
            "leaf_storage_change_mm": (
                float(land.canopy_store[active_flat].mean()) - storage_before["leaf"]) * mm,
            "sealed_storage_change_mm": (
                float(land.sealed_store[active_flat].mean()) - storage_before["sealed"]) * mm,
        }
        # Drainage leaves the model unless the groundwater store catches it
        lost_below = 0.0 if cfg.groundwater.enabled else balance["drainage_mm"]
        balance["balance_error_mm"] = balance["rainfall_mm"] - lost_below - sum(
            v for k, v in balance.items() if k not in ("rainfall_mm", "drainage_mm"))
        wet_base = head_grid[active_flat, -1] >= 0.0
        diag_rows.append({
            "step": step,
            "time_hours": t_elapsed / 3600.0,
            "timestamp": timestamp,
            "mean_theta": mean(theta_mean_grid),
            "mean_runoff_mm_h": mean(runoff_grid) * mm * 3600.0,
            "mean_flow_depth_m": mean(flow_depth),
            "max_flow_depth_m": float(flow_depth[active_mask].max()),
            "mean_lateral_out_mm_h": mean(lateral_out_m) / dt_s * mm * 3600.0,
            "surface_storage_mm": mean(flow_depth) * mm,
            "runon_infiltration_mm": mean(runon_infiltrated_m) * mm,
            "overland_to_channel_mm": mean(captured_m) * mm,
            "lateral_to_channel_mm": mean(to_channel_m) * mm,
            "return_flow_mm": mean(seepage_m) * mm,
            "sealed_runoff_mm": mean(sealed_runoff_m + storm_drain_m) * mm,
            "storm_drain_mm": mean(storm_drain_m) * mm,
            "baseflow_mm": float(baseflow[active_flat].mean()) * mm,
            "water_table_share": float(wet_base.mean()),
            **balance,
        })
        if keep_step_grids:
            theta_mean_steps.append(theta_mean_grid.astype(np.float32))
        timestamps.append(timestamp)
        max_flow_depth = np.maximum(max_flow_depth, flow_depth)
        cum_runoff_m += runoff_grid * dt_s
        cum_runon_inf_m += runon_infiltrated_m
        cum_pond_evap_m += pond_evap_m
        cum_interception_m += interception_m
        cum_sealed_runoff_m += sealed_runoff_m + storm_drain_m
        cum_lateral_m += lateral_out_m + to_channel_m

        # --- 8. Save arrays ---
        if cfg.save_npy_arrays:
            np.save(str(output_dir / f"theta_mean_{step:05d}.npy"), theta_mean_grid)
            np.save(str(output_dir / f"flow_depth_{step:05d}.npy"), flow_depth)
            np.save(str(output_dir / f"flow_vx_{step:05d}.npy"), vx)
            np.save(str(output_dir / f"flow_vy_{step:05d}.npy"), vy)

        if verbose:
            print(
                f"  Step {step:4d} | dt={dt_s:.0f}s | "
                f"mean_θ={diag_rows[-1]['mean_theta']:.3f} | "
                f"max_depth={diag_rows[-1]['max_flow_depth_m']:.4f} m | "
                f"wall={time.monotonic() - step_start:.2f}s"
            )
        step += 1

        if progress_callback is not None and progress_callback(step, n_steps_total) is False:
            print("Simulation cancelled.")
            cancelled = True
            break

    total_wall = time.monotonic() - t_wall_start
    print(f"\nSimulation complete: {step} steps, {total_wall:.1f}s wall time.")

    # -----------------------------------------------------------------------
    # Write diagnostics CSV
    # -----------------------------------------------------------------------
    diag_df = pd.DataFrame(diag_rows)
    for name, series in discharge.items():
        diag_df[f"discharge_{name}_m3_s"] = series
    diag_path = output_dir / "spatial_diagnostics.csv"
    diag_df.to_csv(str(diag_path), index=False)
    print(f"Wrote diagnostics: {diag_path}")

    # -----------------------------------------------------------------------
    # Animations
    # -----------------------------------------------------------------------
    if render_animations and cfg.save_npy_arrays and step > 0:
        from spatial_visualise import animate_spatial_results
        print("Rendering animations…")
        animate_spatial_results(
            output_dir=output_dir,
            dem=dem,
            cell_size_m=cell_size,
            n_steps=step,
            fps=cfg.animation_fps,
            quiver_stride=cfg.quiver_stride,
            snapshot_interval=cfg.snapshot_interval_steps,
        )

    return {
        "theta_mean_final": theta_grid.mean(axis=1).reshape(nrows, ncols),
        "theta_layers_final": theta_grid.reshape(nrows, ncols, col.nz).copy(),
        "theta_mean_steps": (
            np.stack(theta_mean_steps) if theta_mean_steps
            else np.zeros((0, nrows, ncols), dtype=np.float32)
        ),
        "max_flow_depth_m": max_flow_depth,
        "final_flow_depth_m": flow_depth.copy(),
        "depression_storage_m": ds_grid,
        "cumulative_runoff_mm": cum_runoff_m * 1000.0,
        "cumulative_runon_infiltration_mm": cum_runon_inf_m * 1000.0,
        "cumulative_pond_evaporation_mm": cum_pond_evap_m * 1000.0,
        "cumulative_interception_mm": cum_interception_m * 1000.0,
        "cumulative_sealed_runoff_mm": cum_sealed_runoff_m * 1000.0,
        "sealed_fraction": land.sealed.reshape(nrows, ncols).copy(),
        "cumulative_lateral_out_mm": cum_lateral_m * 1000.0,
        "diagnostics": diag_df,
        "timestamps": timestamps,
        "depth_m": depth_m,
        "water_table_depth_m": np.array(
            [richards.water_table_depth(head_grid[i], dz) if active_flat[i] else np.nan
             for i in range(ncells)]).reshape(nrows, ncols),
        "discharge_m3_s": {name: np.array(series) for name, series in discharge.items()},
        "channel_mask": channel_mask,
        "state": {
            "head_m": head_grid.copy(), "flow_depth_m": flow_depth.copy(), "groundwater_m": gw_storage.copy(),
            "channel_m3": channel.volume.copy() if channel else None,
            "leaf_m": land.canopy_store.copy(), "sealed_m": land.sealed_store.copy(),
            "substep_s": next_dt.copy()},
        "n_steps": step,
        "cancelled": cancelled,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="thetaFlow 2-D spatial simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dem", type=Path, help="Path to DEM GeoTIFF.")
    p.add_argument("--landcover", type=Path, help="Path to land-cover GeoTIFF (integer codes).")
    p.add_argument("--soilmap", type=Path, help="Path to soil-type GeoTIFF (integer codes).")
    p.add_argument(
        "--lc-map", type=Path,
        help="JSON file mapping integer land-cover codes to vegetation names "
             '(e.g. {"1":"grass","2":"broadleaf_woodland"}). '
             "Presets for UKCEH LCM, ESA WorldCover and CORINE are in landcover_maps/. "
             "If omitted, codes 1–11 are mapped to built-in vegetation types in order.",
    )
    p.add_argument(
        "--sealed", type=Path,
        help="GeoTIFF of the sealed share of each cell (0-1, or 0-100 with --sealed-percent). "
             "Replaces the vegetation-type values.",
    )
    p.add_argument("--sealed-percent", action="store_true", help="The --sealed raster is in percent.")
    p.add_argument(
        "--soil-types", type=Path, default=Path("soil_types_example.json"),
        help="Path to soil types JSON.",
    )
    p.add_argument(
        "--veg-types", type=Path, default=Path("vegetation_types.json"),
        help="Path to vegetation types JSON.",
    )
    p.add_argument(
        "--cell-size", type=float, default=None,
        help="Model cell size in metres; the DEM is resampled to this. "
             "Overrides cell_size_m in --config.",
    )
    p.add_argument(
        "--native-resolution", action="store_true",
        help="Run at the DEM's own resolution instead of resampling.",
    )
    p.add_argument(
        "--vegetation", type=str, default=None, metavar="TYPE",
        help="Vegetation type for every cell without a (mapped) land-cover code, "
             "e.g. grass or wheat. Default: grass when no --landcover is given.",
    )
    p.add_argument("--forcing", type=Path, help="Path to uniform forcing CSV.")
    p.add_argument(
        "--forcing-dir", type=Path,
        help="Directory of gridded forcing GeoTIFFs (rainfall_NNNNN.tif / pet_NNNNN.tif).",
    )
    p.add_argument(
        "--config", type=Path, default=Path("spatial_config_example.json"),
        help="Path to spatial configuration JSON.",
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("outputs_2d"),
        help="Directory for simulation outputs.",
    )
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1),
                   help="Number of threads for the soil columns.")
    p.add_argument(
        "--outlet", type=float, nargs=2, metavar=("X", "Y"), default=None,
        help="Catchment outlet in the DEM's map coordinates. Simulates only the area "
             "draining to it and turns the stream channel on.",
    )
    p.add_argument(
        "--dem-is-catchment", action="store_true",
        help="The DEM is already cut to the catchment, so every cell drains to --outlet.",
    )
    p.add_argument(
        "--drainage-dem", type=Path,
        help="DEM used only for stream directions and the catchment outline, e.g. with streams "
             "burned in.",
    )
    p.add_argument(
        "--gauge", nargs=3, action="append", metavar=("NAME", "X", "Y"), default=[],
        help="Record stream discharge at this point too (repeatable; needs --outlet).",
    )
    p.add_argument(
        "--synthetic", action="store_true",
        help="Run a synthetic test case (no real DEM/inputs required).",
    )
    p.add_argument(
        "--synthetic-size", type=int, default=10,
        help="Grid size N for synthetic test (N×N cells).",
    )
    return p


def _catchment_above(dem, meta, outlet_xy, gauges, parser, clipped):
    """Turn map coordinates into cells and find the catchment above the outlet."""
    def cell(x, y):
        col, row = (int(np.floor(v)) for v in ~meta.transform * (float(x), float(y)))
        return row, col

    try:
        return catchment.above_outlet(
            dem, cell(*outlet_xy), {n: cell(x, y) for n, x, y in gauges}, clipped=clipped)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: Optional[list[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # -----------------------------------------------------------------------
    # Load config
    # -----------------------------------------------------------------------
    cfg_path = args.config
    if cfg_path.exists():
        cfg = load_spatial_config(cfg_path)
    else:
        print(f"Config file {cfg_path} not found, using defaults.")
        cfg = SpatialConfig()
    if args.cell_size is not None:
        cfg.cell_size_m = args.cell_size

    # -----------------------------------------------------------------------
    # Synthetic mode
    # -----------------------------------------------------------------------
    if args.synthetic or args.dem is None:
        print("Running in synthetic test mode…")
        N = args.synthetic_size
        dem = _generate_synthetic_dem(nrows=N, ncols=N, cell_size=cfg.cell_size_m)
        landcover_codes = np.ones((N, N), dtype=np.int32)  # all grass (code 1)
        soil_codes = np.ones((N, N), dtype=np.int32)       # all soil type 1
        code_to_veg_name: dict[int, str] = {1: "grass"}
        veg_json = args.veg_types if args.veg_types.exists() else Path("vegetation_types.json")
        soil_types_json = args.soil_types if args.soil_types.exists() else None

        # Use example forcing
        forcing_path = args.forcing or Path("forcing_example.csv")
        if forcing_path.exists():
            forcing_df = read_uniform_forcing(forcing_path, cfg.simulation.default_dt_hours)
            # Limit to first 5 steps for quick test
            forcing_df = forcing_df.head(5).copy()
        else:
            # Minimal synthetic forcing
            forcing_df = pd.DataFrame({
                "rainfall_mm_h": [0.0, 5.0, 15.0, 2.0, 0.0],
                "pet_mm_h": [0.2, 0.1, 0.1, 0.2, 0.3],
            })
            forcing_df = _process_forcing_df(forcing_df, cfg.simulation.default_dt_hours, "<synthetic>")

        run_spatial_simulation(
            dem=dem,
            landcover_codes=landcover_codes,
            soil_codes=soil_codes,
            veg_json_path=veg_json,
            soil_types_json_path=soil_types_json,
            code_to_veg_name=code_to_veg_name,
            forcing_uniform=forcing_df,
            forcing_gridded=None,
            cfg=cfg,
            output_dir=args.output_dir,
            n_workers=args.workers,
        )
        return

    # -----------------------------------------------------------------------
    # Real data mode
    # -----------------------------------------------------------------------
    from spatial_utils import read_dem, read_raster_float, read_raster_int

    print(f"Loading DEM: {args.dem}")
    dem, meta = read_dem(
        args.dem, target_cell_size_m=None if args.native_resolution else cfg.cell_size_m
    )
    cfg.cell_size_m = meta.cell_size_m
    active_mask = np.isfinite(dem)
    if not active_mask.any():
        parser.error(f"DEM {args.dem} contains no valid elevation cells.")
    print(
        f"  DEM shape: {dem.shape}  cell size: {meta.cell_size_m:g} m  "
        f"valid cells: {int(active_mask.sum())}"
    )

    drainage: Optional[np.ndarray] = None
    if args.drainage_dem:
        drainage = read_raster_float(args.drainage_dem, meta)
        drainage = np.where(active_mask, np.where(np.isfinite(drainage), drainage, dem), np.nan)

    outlet_cell: Optional[tuple[int, int]] = None
    gauge_cells: dict[str, tuple[int, int]] = {}
    if args.outlet is not None:
        outlet_cell, gauge_cells, active_mask = _catchment_above(
            dem if drainage is None else drainage, meta, args.outlet, args.gauge, parser,
            args.dem_is_catchment)
        cfg.channel.enabled = True
        print(f"  Catchment above the outlet: {active_mask.sum() * meta.cell_size_m**2 / 1e6:.2f} km2")
    elif args.gauge:
        parser.error("--gauge needs --outlet")

    landcover_codes: Optional[np.ndarray] = None
    if args.landcover:
        print(f"Loading land cover: {args.landcover}")
        landcover_codes = read_raster_int(args.landcover, meta)

    sealed: Optional[np.ndarray] = None
    if args.sealed:
        print(f"Loading sealed share: {args.sealed}")
        sealed = read_raster_float(args.sealed, meta) / (100.0 if args.sealed_percent else 1.0)

    soil_codes: Optional[np.ndarray] = None
    if args.soilmap:
        print(f"Loading soil map: {args.soilmap}")
        soil_codes = read_raster_int(args.soilmap, meta)

    # Build code → name mapping
    code_to_veg_name_real: dict[int, str] = {}
    if args.lc_map and args.lc_map.exists():
        from spatial_utils import load_code_map
        code_to_veg_name_real = load_code_map(args.lc_map)
    else:
        # Default: map 1–len(VEGETATION_LIBRARY) in order
        for i, name in enumerate(VEGETATION_LIBRARY, start=1):
            code_to_veg_name_real[i] = name

    veg_json = args.veg_types if args.veg_types.exists() else Path("vegetation_types.json")
    soil_types_json = args.soil_types if args.soil_types.exists() else None

    if args.vegetation is not None:
        from spatial_utils import load_vegetation_types
        known = load_vegetation_types(veg_json)
        if args.vegetation not in known:
            parser.error(
                f"Unknown vegetation type {args.vegetation!r}; "
                f"choose from: {', '.join(sorted(known))}"
            )

    # Forcing
    forcing_df_real: Optional[pd.DataFrame] = None
    forcing_grid_real: Optional[list[dict]] = None

    if args.forcing:
        forcing_df_real = read_uniform_forcing(args.forcing, cfg.simulation.default_dt_hours)
    elif args.forcing_dir:
        from spatial_utils import read_gridded_forcing
        forcing_grid_real = read_gridded_forcing(
            args.forcing_dir, meta, cfg.simulation.default_dt_hours
        )
    else:
        parser.error("Provide --forcing (CSV) or --forcing-dir (gridded GeoTIFFs)")

    run_spatial_simulation(
        dem=dem,
        landcover_codes=landcover_codes,
        soil_codes=soil_codes,
        veg_json_path=veg_json,
        soil_types_json_path=soil_types_json,
        code_to_veg_name=code_to_veg_name_real,
        forcing_uniform=forcing_df_real,
        forcing_gridded=forcing_grid_real,
        cfg=cfg,
        output_dir=args.output_dir,
        n_workers=args.workers,
        default_vegetation=args.vegetation,
        active_mask=active_mask,
        sealed_fraction_grid=sealed,
        outlet=outlet_cell,
        drainage_dem=None if drainage is None else np.where(np.isfinite(drainage), drainage, dem),
        gauges=gauge_cells,
    )


if __name__ == "__main__":
    main()
