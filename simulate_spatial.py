#!/usr/bin/env python3
"""thetaFlow 2-D spatial simulation.

Each grid cell contains an independent 1-D Richards-equation soil column
(from simulate_soil_column.py).  Surface runoff and subsurface lateral
throughflow are routed between cells using FD8 multiple-flow-direction
routing.  Overland-flow velocity is computed with the Darcy–Weisbach
equation.

Usage
-----
python simulate_spatial.py \\
    --dem dem.tif \\
    --landcover landcover.tif \\
    --soilmap soilmap.tif \\
    --soil-types soil_types.json \\
    --veg-types vegetation_types.json \\
    --lc-map landcover_code_map.json \\
    --forcing forcing.csv \\
    --config spatial_config_example.json \\
    --output-dir outputs_2d/ \\
    --workers 4

For gridded forcing use ``--forcing-dir`` instead of ``--forcing``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Imports from the 1-D module (must be on PYTHONPATH / same directory)
# ---------------------------------------------------------------------------
from simulate_soil_column import (
    ColumnConfig,
    SimulationConfig,
    SimulationState,
    SoilProperties,
    VegetationType,
    VEGETATION_LIBRARY,
    build_column_geometry,
    head_from_theta,
    one_substep,
    estimate_stable_dt_seconds,
    theta_from_head,
    _process_forcing_df,
)

from spatial_utils import (
    RasterMeta,
    compute_slope_grid,
    compute_fd8_weights,
    fd8_route_flux,
    update_flow_depth,
    build_friction_factor_grid,
    build_depression_storage_grid,
    read_uniform_forcing,
)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpatialConfig:
    """Configuration for a spatial simulation run."""

    cell_size_m: float = 50.0
    column: ColumnConfig = field(default_factory=lambda: ColumnConfig(nz=50, dz_m=0.02))
    simulation: SimulationConfig = field(
        default_factory=lambda: SimulationConfig(
            initial_head_m=-1.0,
            default_dt_hours=1.0,
            max_substep_seconds=60.0,
            min_theta_buffer=0.002,
        )
    )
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


def load_spatial_config(config_path: Path) -> SpatialConfig:
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    col = raw.get("column", {})
    sim_raw = raw.get("simulation", {})
    out = raw.get("output", {})

    column = ColumnConfig(
        nz=int(col.get("nz", 50)),
        dz_m=float(col.get("dz_m", 0.02)),
    )
    simulation = SimulationConfig(
        initial_head_m=float(sim_raw.get("initial_head_m", -1.0)),
        default_dt_hours=float(sim_raw.get("default_dt_hours", 1.0)),
        max_substep_seconds=float(sim_raw.get("max_substep_seconds", 60.0)),
        min_theta_buffer=float(sim_raw.get("min_theta_buffer", 0.002)),
        max_dtheta_per_substep=float(sim_raw.get("max_dtheta_per_substep", 0.002)),
        min_substep_seconds=float(sim_raw.get("min_substep_seconds", 1.0)),
        green_ampt_wetting_front_suction_m=float(
            sim_raw.get("green_ampt_wetting_front_suction_m", 0.11)
        ),
        slope_angle_deg=float(sim_raw.get("slope_angle_deg", 1.0)),
        hillslope_flow_path_m=float(
            sim_raw.get("hillslope_flow_path_m", 50.0)
        ),
        latitude=sim_raw.get("latitude"),
        longitude=sim_raw.get("longitude"),
    )

    return SpatialConfig(
        cell_size_m=float(raw.get("cell_size_m", 50.0)),
        column=column,
        simulation=simulation,
        fd8_exponent=float(raw.get("fd8_exponent", 1.1)),
        darcy_weisbach_f_overrides=raw.get("darcy_weisbach_f_overrides", {}),
        depression_storage_m=float(raw.get("depression_storage_m", 0.0)),
        depression_storage_overrides=raw.get("depression_storage_overrides", {}),
        save_npy_arrays=bool(out.get("save_npy_arrays", True)),
        snapshot_interval_steps=int(out.get("snapshot_interval_steps", 1)),
        animation_fps=int(out.get("animation_fps", 4)),
        quiver_stride=int(out.get("quiver_stride", 2)),
    )


# ---------------------------------------------------------------------------
# Per-cell worker (runs in a subprocess)
# ---------------------------------------------------------------------------

def _run_cell(
    cell_idx: int,
    state_theta: np.ndarray,
    state_head: np.ndarray,
    soil_props: tuple,
    sim_cfg_dict: dict,
    col_nz: int,
    col_dz: float,
    rainfall_mm_h: float,
    pet_mm_h: float,
    duration_s: float,
    veg_dict: Optional[dict],
    lateral_inflow_m_per_s: float,
    cumulative_infiltration_m_in: float,
    ponded_depth_m: float = 0.0,
) -> tuple[int, np.ndarray, np.ndarray, float, float, float, float, float]:
    """Process one soil column for one forcing timestep.

    All arguments are plain Python/numpy objects to be picklable for
    subprocess transport.  Surface water already on the cell
    (*ponded_depth_m*: run-on from upslope and water held in depression
    storage) is offered for infiltration alongside rainfall, spread evenly
    over the timestep.

    Returns
    -------
    cell_idx, new_theta, new_head, runoff_m_per_s, lateral_out_m_per_s,
    cumulative_infiltration_m, aet_m_per_s, drainage_m_per_s

    ``runoff_m_per_s`` (surface water not infiltrated, including the
    returned ponded water and saturation excess) and ``lateral_out_m_per_s``
    are averages over the timestep.
    """
    # Reconstruct objects from plain dicts / tuples
    soil = SoilProperties(*soil_props)
    sim = SimulationConfig(**sim_cfg_dict)

    veg: Optional[VegetationType] = None
    if veg_dict is not None:
        veg = VegetationType(
            name=veg_dict["name"],
            rooting_depth_m=veg_dict["rooting_depth_m"],
            pet_scale=veg_dict["pet_scale"],
            description=veg_dict.get("description", ""),
        )

    state = SimulationState(head_m=state_head.copy(), theta=state_theta.copy())
    _, depth_m = build_column_geometry(col_nz, col_dz)

    cumulative_infiltration_m = max(cumulative_infiltration_m_in, 1.0e-6)
    water_supply_mm_h = rainfall_mm_h + max(ponded_depth_m, 0.0) / max(duration_s, 1.0e-9) * 1000.0 * 3600.0
    remaining_s = duration_s
    n_iter = 0
    runoff_m = 0.0
    lateral_out_m = 0.0
    aet_m = 0.0
    drainage_m = 0.0

    while remaining_s > 1.0e-9:
        n_iter += 1
        if n_iter > 500_000:
            warnings.warn(f"Cell {cell_idx}: exceeded max substeps, truncating.")
            break

        candidate_max_dt = min(sim.max_substep_seconds, remaining_s)
        stable_dt = estimate_stable_dt_seconds(
            state, soil, sim, cumulative_infiltration_m, col_dz,
            water_supply_mm_h, pet_mm_h,
            sim.min_theta_buffer, sim.max_dtheta_per_substep,
            candidate_max_dt, sim.min_substep_seconds,
            depth_m=depth_m, vegetation=veg,
        )
        dt_s = min(candidate_max_dt, stable_dt, remaining_s)

        state, diag, cumulative_infiltration_m = one_substep(
            state, soil, sim, cumulative_infiltration_m, col_dz, dt_s,
            water_supply_mm_h, pet_mm_h,
            sim.min_theta_buffer,
            depth_m=depth_m, vegetation=veg,
            lateral_inflow_m_per_s=lateral_inflow_m_per_s,
        )
        runoff_m += diag["runoff_flux_m_per_s"] * dt_s
        lateral_out_m += diag["lateral_throughflow_flux_m_per_s"] * dt_s
        aet_m += diag["aet_flux_m_per_s"] * dt_s
        drainage_m += diag["bottom_downward_flux_m_per_s"] * dt_s
        remaining_s -= dt_s

    elapsed_s = max(duration_s - remaining_s, 1.0e-9)
    runoff = runoff_m / elapsed_s
    lateral_out = lateral_out_m / elapsed_s

    return (cell_idx, state.theta, state.head_m, runoff, lateral_out, cumulative_infiltration_m,
            aet_m / elapsed_s, drainage_m / elapsed_s)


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
    n_workers : number of ProcessPoolExecutor workers; ``<= 1`` runs every
        cell in the calling process (required inside QGIS)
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
    evaporated), ``cumulative_lateral_out_mm``, ``depression_storage_m`` (nrows, ncols),
    ``diagnostics`` (DataFrame), ``timestamps`` (list),
    ``depth_m`` (nz,), ``n_steps`` and ``cancelled``.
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

    # theta_grid and head_grid: shape (nrows*ncols, nz)
    theta_grid = np.zeros((ncells, col.nz), dtype=float)
    head_grid = np.zeros((ncells, col.nz), dtype=float)
    for idx in range(ncells):
        soil = soil_list[idx] or fallback_soil
        h0 = np.full(col.nz, base_sim.initial_head_m)
        t0 = theta_from_head(h0, soil)
        theta_grid[idx] = t0
        head_grid[idx] = h0

    flow_depth = np.zeros((nrows, ncols), dtype=float)

    # -----------------------------------------------------------------------
    # Per-cell SimulationConfig (slope from DEM)
    # -----------------------------------------------------------------------
    def _make_sim_cfg(r: int, c: int) -> SimulationConfig:
        slope_angle_deg = float(np.degrees(np.arctan(slope_grid[r, c])))
        return SimulationConfig(
            initial_head_m=base_sim.initial_head_m,
            default_dt_hours=base_sim.default_dt_hours,
            max_substep_seconds=base_sim.max_substep_seconds,
            min_theta_buffer=base_sim.min_theta_buffer,
            max_dtheta_per_substep=base_sim.max_dtheta_per_substep,
            min_substep_seconds=base_sim.min_substep_seconds,
            green_ampt_wetting_front_suction_m=base_sim.green_ampt_wetting_front_suction_m,
            slope_angle_deg=slope_angle_deg,
            hillslope_flow_path_m=cell_size,
            latitude=base_sim.latitude,
            longitude=base_sim.longitude,
        )

    sim_configs = [_make_sim_cfg(r, c) for r in range(nrows) for c in range(ncols)]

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
    # Helper to serialise objects for subprocess
    # -----------------------------------------------------------------------
    def _soil_tuple(sp: SoilProperties) -> tuple:
        return (sp.theta_r, sp.theta_s, sp.alpha_per_m, sp.n,
                sp.ks_m_per_s, sp.pore_connectivity)

    def _sim_dict(sc: SimulationConfig) -> dict:
        return {
            "initial_head_m": sc.initial_head_m,
            "default_dt_hours": sc.default_dt_hours,
            "max_substep_seconds": sc.max_substep_seconds,
            "min_theta_buffer": sc.min_theta_buffer,
            "max_dtheta_per_substep": sc.max_dtheta_per_substep,
            "min_substep_seconds": sc.min_substep_seconds,
            "green_ampt_wetting_front_suction_m": sc.green_ampt_wetting_front_suction_m,
            "slope_angle_deg": sc.slope_angle_deg,
            "hillslope_flow_path_m": sc.hillslope_flow_path_m,
            "latitude": sc.latitude,
            "longitude": sc.longitude,
        }

    def _veg_dict(v: Optional[VegetationType]) -> Optional[dict]:
        if v is None:
            return None
        return {
            "name": v.name,
            "rooting_depth_m": v.rooting_depth_m,
            "pet_scale": v.pet_scale,
            "description": v.description,
        }

    # -----------------------------------------------------------------------
    # Main timestep loop
    # -----------------------------------------------------------------------
    diag_rows: list[dict] = []
    step = 0
    t_elapsed = 0.0
    cancelled = False

    # Per-cell cumulative infiltration carried across timesteps (Green-Ampt)
    cum_infilt_grid = np.full(ncells, 1.0e-6, dtype=float)
    lateral_out_grid = np.zeros((nrows, ncols))

    # Accumulated result grids
    theta_mean_steps: list[np.ndarray] = []
    timestamps: list[object] = []
    max_flow_depth = np.zeros((nrows, ncols))
    cum_runoff_m = np.zeros((nrows, ncols))
    cum_lateral_m = np.zeros((nrows, ncols))
    cum_runon_inf_m = np.zeros((nrows, ncols))
    cum_pond_evap_m = np.zeros((nrows, ncols))

    print("Starting simulation…")
    t_wall_start = time.monotonic()

    with ExitStack() as stack:
        pool = (
            stack.enter_context(ProcessPoolExecutor(max_workers=n_workers))
            if n_workers > 1 else None
        )
        for dt_s, rain_grid, pet_grid, timestamp in _forcing_steps():
            step_start = time.monotonic()

            # --- 0. Evaporation of ponded surface water ---
            # Ponded water (run-on and depression storage) evaporates at the
            # open-water rate PET first; only the remaining PET is passed on
            # to soil evaporation / transpiration.
            pet_flux_grid = np.maximum(pet_grid, 0.0) / 1000.0 / 3600.0
            surface_storage_before = float(flow_depth[active_mask].mean())
            pond_evap_m = np.minimum(flow_depth, pet_flux_grid * dt_s)
            pond_evap_m[~active_mask] = 0.0
            flow_depth = flow_depth - pond_evap_m
            pet_grid = np.maximum(pet_flux_grid - pond_evap_m / dt_s, 0.0) * 1000.0 * 3600.0

            # --- 1. Subsurface lateral throughflow redistribution from previous step ---
            subsurface_inflow = fd8_route_flux(lateral_out_grid, fd8_weights)

            # --- 2. Run soil columns (in-process or parallel) ---
            runoff_grid = np.zeros((nrows, ncols))
            new_lateral_out_grid = np.zeros((nrows, ncols))
            aet_grid = np.zeros((nrows, ncols))
            drainage_grid = np.zeros((nrows, ncols))
            soil_storage_before = theta_grid[active_flat].sum() * col.dz_m / n_active
            step_rain_mm_h = float(rain_grid[active_mask].mean())

            def _cell_args(idx: int) -> tuple:
                r, c = divmod(idx, ncols)
                return (
                    idx,
                    theta_grid[idx].copy(),
                    head_grid[idx].copy(),
                    _soil_tuple(soil_list[idx] or fallback_soil),
                    _sim_dict(sim_configs[idx]),
                    col.nz,
                    col.dz_m,
                    float(rain_grid[r, c]),
                    float(pet_grid[r, c]),
                    dt_s,
                    _veg_dict(veg_list[idx]),
                    float(subsurface_inflow[r, c]),
                    float(cum_infilt_grid[idx]),
                    float(flow_depth[r, c]),
                )

            if pool is None:
                results = (_run_cell(*_cell_args(idx)) for idx in active_idx)
            else:
                futures = [pool.submit(_run_cell, *_cell_args(idx)) for idx in active_idx]
                results = (future.result() for future in as_completed(futures))

            for result in results:
                (idx, new_theta, new_head, runoff,
                 lat_out, new_cum_inf, aet, drainage) = result
                r, c = divmod(idx, ncols)
                theta_grid[idx] = new_theta
                head_grid[idx] = new_head
                runoff_grid[r, c] = runoff
                new_lateral_out_grid[r, c] = lat_out
                cum_infilt_grid[idx] = new_cum_inf
                aet_grid[r, c] = aet
                drainage_grid[r, c] = drainage

            runoff_grid[~active_mask] = 0.0
            new_lateral_out_grid[~active_mask] = 0.0
            lateral_out_grid = new_lateral_out_grid

            # --- 3. Overland-flow routing (Darcy–Weisbach + FD8, CFL-substepped) ---
            # The columns were offered rain + ponded water; runoff_grid is what
            # they did not take.  Ponded water is assumed to infiltrate first,
            # the rest stays on the surface and the rainfall / saturation
            # excess is added as the runoff source over the step.
            infiltrated_m = rain_grid / 1000.0 / 3600.0 * dt_s + flow_depth - runoff_grid * dt_s
            runon_infiltrated_m = np.clip(infiltrated_m, 0.0, flow_depth)
            runon_infiltrated_m[~active_mask] = 0.0
            surface_start = flow_depth - runon_infiltrated_m
            runoff_grid = np.maximum(runoff_grid * dt_s - surface_start, 0.0) / dt_s
            runoff_grid[~active_mask] = 0.0

            # Water leaving through domain-edge outlets or onto inactive cells
            # leaves the domain.
            surface_before = float(surface_start[active_mask].sum() + runoff_grid[active_mask].sum() * dt_s)
            flow_depth, vx, vy = update_flow_depth(
                surface_start, runoff_grid, slope_grid, f_grid, fd8_weights,
                cell_size, dt_s,
                dem=dem_clean, depression_storage_m=ds_grid, active_mask=active_mask,
                fd8_exponent=cfg.fd8_exponent,
            )
            outflow_m = surface_before - float(flow_depth[active_mask].sum())

            # --- 4. Record diagnostics ---
            theta_mean_grid = theta_grid.mean(axis=1).reshape(nrows, ncols)
            t_elapsed += dt_s
            # Domain-mean water balance for the step (mm).  Lateral outflow is
            # passed on at the next step, so out minus in is the net exchange.
            soil_storage = theta_grid[active_flat].sum() * col.dz_m / n_active
            balance = {
                "rainfall_mm": step_rain_mm_h * dt_s / 3600.0,
                "soil_et_mm": float(aet_grid[active_mask].mean()) * dt_s * 1000.0,
                "drainage_mm": float(drainage_grid[active_mask].mean()) * dt_s * 1000.0,
                "net_lateral_out_mm": float(
                    (lateral_out_grid - subsurface_inflow)[active_mask].mean()) * dt_s * 1000.0,
                "soil_storage_change_mm": (soil_storage - soil_storage_before) * 1000.0,
                "surface_storage_change_mm": (
                    float(flow_depth[active_mask].mean()) - surface_storage_before) * 1000.0,
            }
            balance["balance_error_mm"] = (
                balance["rainfall_mm"] - balance["soil_et_mm"]
                - float(pond_evap_m[active_mask].mean()) * 1000.0 - outflow_m / n_active * 1000.0
                - balance["drainage_mm"] - balance["net_lateral_out_mm"]
                - balance["soil_storage_change_mm"] - balance["surface_storage_change_mm"]
            )
            diag_rows.append(
                {
                    "step": step,
                    "time_hours": t_elapsed / 3600.0,
                    "timestamp": timestamp,
                    "mean_theta": float(theta_mean_grid[active_mask].mean()),
                    "mean_runoff_mm_h": float(runoff_grid[active_mask].mean()) * 1000.0 * 3600.0,
                    "mean_flow_depth_m": float(flow_depth[active_mask].mean()),
                    "max_flow_depth_m": float(flow_depth[active_mask].max()),
                    "mean_lateral_out_mm_h": float(lateral_out_grid[active_mask].mean()) * 1000.0 * 3600.0,
                    "surface_storage_mm": float(flow_depth[active_mask].mean()) * 1000.0,
                    "surface_outflow_mm": outflow_m / n_active * 1000.0,
                    "runon_infiltration_mm": float(runon_infiltrated_m[active_mask].mean()) * 1000.0,
                    "pond_evaporation_mm": float(pond_evap_m[active_mask].mean()) * 1000.0,
                    **balance,
                }
            )
            theta_mean_steps.append(theta_mean_grid.astype(np.float32))
            timestamps.append(timestamp)
            max_flow_depth = np.maximum(max_flow_depth, flow_depth)
            cum_runoff_m += runoff_grid * dt_s
            cum_runon_inf_m += runon_infiltrated_m
            cum_pond_evap_m += pond_evap_m
            cum_lateral_m += lateral_out_grid * dt_s

            # --- 5. Save arrays ---
            if cfg.save_npy_arrays:
                np.save(str(output_dir / f"theta_mean_{step:05d}.npy"), theta_mean_grid)
                np.save(str(output_dir / f"flow_depth_{step:05d}.npy"), flow_depth)
                np.save(str(output_dir / f"flow_vx_{step:05d}.npy"), vx)
                np.save(str(output_dir / f"flow_vy_{step:05d}.npy"), vy)

            step_dur = time.monotonic() - step_start
            print(
                f"  Step {step:4d} | dt={dt_s:.0f}s | "
                f"mean_θ={diag_rows[-1]['mean_theta']:.3f} | "
                f"max_depth={diag_rows[-1]['max_flow_depth_m']:.4f} m | "
                f"wall={step_dur:.1f}s"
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
        "cumulative_lateral_out_mm": cum_lateral_m * 1000.0,
        "diagnostics": diag_df,
        "timestamps": timestamps,
        "depth_m": depth_m,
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
                   help="Number of CPU worker processes.")
    p.add_argument(
        "--synthetic", action="store_true",
        help="Run a synthetic test case (no real DEM/inputs required).",
    )
    p.add_argument(
        "--synthetic-size", type=int, default=10,
        help="Grid size N for synthetic test (N×N cells).",
    )
    return p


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
    from spatial_utils import read_dem, read_raster_int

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

    landcover_codes: Optional[np.ndarray] = None
    if args.landcover:
        print(f"Loading land cover: {args.landcover}")
        landcover_codes = read_raster_int(args.landcover, meta)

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
    )


if __name__ == "__main__":
    main()
