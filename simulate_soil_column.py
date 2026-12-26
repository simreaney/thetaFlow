#!/usr/bin/env python3
"""Richards-equation soil column simulation for a 1D vertical soil column.

The numerics live in :mod:`richards`; this module holds the soil, vegetation
and forcing definitions, the 1-D driver and its command line.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import land_surface
import richards


@dataclass
class VegetationType:
    """Physical characteristics of a vegetation type that affect the soil water balance."""

    name: str
    rooting_depth_m: float  # depth to which roots actively extract water
    # Fraction of PET that this vegetation type can achieve at field conditions (0–1).
    # Used to scale PET to actual plant water demand relative to a reference crop.
    pet_scale: float = 1.0
    # Optional short description
    description: str = ""
    # Share of the demand met by transpiration when the plant has roots; the
    # rest is evaporation from the soil surface.
    canopy_cover: float = 1.0
    # Water-stress heads (m) of Feddes et al. (1978).  Uptake is zero wetter than
    # the 1st (waterlogging), full between the 2nd and 3rd, and falls to zero at
    # the 4th (wilting).  Equal 1st and 2nd values switch waterlogging stress off.
    stress_heads_m: tuple[float, float, float, float] = (-0.1, -0.25, -5.0, -150.0)
    # Rain the leaves can hold, per unit area of canopy
    interception_capacity_mm: float = 0.0
    # Lowest drying rate of wet leaves.  Tall, rough canopies take heat from the
    # wind, so they dry in winter and at night when PET is close to zero
    wet_canopy_evaporation_mm_h: float = 0.0
    # Share of the ground covered by roofs, roads and paving (0-1)
    sealed_fraction: float = 0.0


# ---------------------------------------------------------------------------
# Built-in vegetation library
#
# Stress heads for crops follow the tables of Wesseling et al. (1991) and Taylor
# & Ashcroft (1972) distributed with HYDRUS, using the low-demand value for the
# start of drought stress.  Woodland and moorland values are generic estimates.
# ---------------------------------------------------------------------------
VEGETATION_LIBRARY: dict[str, VegetationType] = {
    "grass": VegetationType(
        name="grass",
        rooting_depth_m=0.30,
        pet_scale=1.0,
        description="Short managed or natural grass sward.",
        stress_heads_m=(-0.1, -0.25, -8.0, -80.0),
        interception_capacity_mm=0.5,
    ),
    "broadleaf_woodland": VegetationType(
        name="broadleaf_woodland",
        rooting_depth_m=1.50,
        pet_scale=1.1,
        description="Deciduous broadleaf trees (oak, ash, beech, etc.).",
        stress_heads_m=(-0.1, -0.25, -10.0, -150.0),
        interception_capacity_mm=1.0,
        wet_canopy_evaporation_mm_h=0.07,
    ),
    "coniferous_woodland": VegetationType(
        name="coniferous_woodland",
        rooting_depth_m=1.20,
        pet_scale=1.05,
        description="Evergreen coniferous plantation or native forest.",
        stress_heads_m=(-0.1, -0.25, -10.0, -150.0),
        interception_capacity_mm=1.2,
        wet_canopy_evaporation_mm_h=0.15,
    ),
    "moorland": VegetationType(
        name="moorland",
        rooting_depth_m=0.20,
        pet_scale=0.7,
        description="Upland heath and blanket bog dominated by heather and sedge.",
        stress_heads_m=(0.0, 0.0, -5.0, -150.0),
        interception_capacity_mm=0.8,
    ),
    "wheat": VegetationType(
        name="wheat",
        rooting_depth_m=1.00,
        pet_scale=1.0,
        description="Winter or spring wheat cereal crop.",
        stress_heads_m=(0.0, -0.01, -9.0, -160.0),
        interception_capacity_mm=0.6,
    ),
    "maize": VegetationType(
        name="maize",
        rooting_depth_m=1.20,
        pet_scale=1.15,
        description="Silage or grain maize.",
        stress_heads_m=(-0.15, -0.3, -6.0, -80.0),
        interception_capacity_mm=0.6,
    ),
    "oilseed_rape": VegetationType(
        name="oilseed_rape",
        rooting_depth_m=0.90,
        pet_scale=1.0,
        description="Winter oilseed rape (canola).",
        stress_heads_m=(-0.1, -0.25, -6.0, -150.0),
        interception_capacity_mm=0.6,
    ),
    "sugar_beet": VegetationType(
        name="sugar_beet",
        rooting_depth_m=1.00,
        pet_scale=1.0,
        description="Sugar beet root crop.",
        stress_heads_m=(-0.1, -0.25, -6.0, -160.0),
        interception_capacity_mm=0.6,
    ),
    "potato": VegetationType(
        name="potato",
        rooting_depth_m=0.60,
        pet_scale=1.05,
        description="Potato tuber crop.",
        stress_heads_m=(-0.1, -0.25, -6.0, -160.0),
        interception_capacity_mm=0.6,
    ),
    "bare_soil": VegetationType(
        name="bare_soil",
        rooting_depth_m=0.0,
        pet_scale=0.3,
        description="No vegetation; evaporation from soil surface only.",
    ),
    "urban": VegetationType(
        name="urban",
        rooting_depth_m=0.30,
        pet_scale=1.0,
        description="Dense built-up area: mostly sealed, the rest is grass.",
        stress_heads_m=(-0.1, -0.25, -8.0, -80.0),
        sealed_fraction=0.8,
        interception_capacity_mm=0.5,
    ),
    "suburban": VegetationType(
        name="suburban",
        rooting_depth_m=0.30,
        pet_scale=1.0,
        description="Houses with gardens: about half sealed, the rest is grass.",
        stress_heads_m=(-0.1, -0.25, -8.0, -80.0),
        sealed_fraction=0.5,
        interception_capacity_mm=0.5,
    ),
}


@dataclass
class SoilProperties:
    """Van Genuchten–Mualem soil hydraulic properties.

    Each field may be a scalar (uniform with depth) or a 1-D array with one
    value per column layer (properties varying with depth).
    """

    theta_r: float
    theta_s: float
    alpha_per_m: float
    n: float
    ks_m_per_s: float
    pore_connectivity: float = 0.5

    @property
    def m(self) -> float:
        return 1.0 - 1.0 / self.n


@dataclass
class ColumnConfig:
    nz: int
    dz_m: float


@dataclass
class SimulationConfig:
    initial_head_m: float = -1.0
    default_dt_hours: float = 1.0
    max_substep_seconds: float = 900.0
    # Largest moisture change aimed for per sub-step; smaller is more accurate
    max_dtheta_per_substep: float = 0.01
    min_substep_seconds: float = 1.0e-3
    slope_angle_deg: float = 0.0
    hillslope_flow_path_m: float = 50.0
    # Base of the column: "free_drainage", "no_flow", "water_table" (needs
    # water_table_depth_m) or "limited_drainage" (needs base_conductivity_m_per_s)
    lower_boundary: str = "free_drainage"
    water_table_depth_m: Optional[float] = None
    base_conductivity_m_per_s: Optional[float] = None
    # Water that can stand on the surface before it runs off
    max_ponding_m: float = 0.0
    specific_storage_per_m: float = 1.0e-4
    # Start at rest above and below this water table instead of at initial_head_m
    initial_water_table_depth_m: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    # Leaves and sealed ground (see land_surface.py)
    interception: bool = True
    sealed_surfaces: bool = True
    sealed_storage_mm: float = 0.5       # water held on roofs and roads
    # Share of sealed runoff that enters storm drains, which lead to the nearest
    # stream reach.  The rest runs over the land surface
    storm_drain_share: float = 0.0
    # Accepted so that older configuration files still load.  The implicit
    # solver derives infiltration and evaporation limits from the soil physics.
    min_theta_buffer: Optional[float] = None
    green_ampt_wetting_front_suction_m: Optional[float] = None

    def initial_heads(self, depth_m: np.ndarray) -> np.ndarray:
        if self.initial_water_table_depth_m is not None:
            return np.asarray(depth_m, float) - self.initial_water_table_depth_m
        return np.full(len(depth_m), float(self.initial_head_m))

    def boundary_value(self, column_depth_m: float) -> float:
        """Number the solver needs for the chosen lower boundary."""
        if self.lower_boundary not in richards.LOWER_BOUNDARIES:
            raise ValueError(
                f"Unknown lower_boundary {self.lower_boundary!r}; "
                f"choose from {', '.join(richards.LOWER_BOUNDARIES)}."
            )
        if self.lower_boundary == "water_table":
            if self.water_table_depth_m is None:
                raise ValueError("lower_boundary 'water_table' needs water_table_depth_m.")
            return column_depth_m - self.water_table_depth_m
        if self.lower_boundary == "limited_drainage":
            if self.base_conductivity_m_per_s is None or self.base_conductivity_m_per_s < 0.0:
                raise ValueError("lower_boundary 'limited_drainage' needs base_conductivity_m_per_s >= 0.")
            return self.base_conductivity_m_per_s
        return 0.0


def effective_saturation_from_head(head_m: np.ndarray, soil: SoilProperties) -> np.ndarray:
    suction = np.maximum(-head_m, 0.0)
    se_unsat = (1.0 + (soil.alpha_per_m * suction) ** soil.n) ** (-soil.m)
    return np.where(head_m >= 0.0, 1.0, se_unsat)


def theta_from_head(
    head_m: np.ndarray,
    soil: SoilProperties,
    theta_s_profile: Optional[np.ndarray] = None,
) -> np.ndarray:
    se = effective_saturation_from_head(head_m, soil)
    theta_s = theta_s_profile if theta_s_profile is not None else soil.theta_s
    return soil.theta_r + se * (theta_s - soil.theta_r)


def hydraulic_conductivity(head_m: np.ndarray, soil: SoilProperties) -> np.ndarray:
    se = effective_saturation_from_head(head_m, soil)
    se = np.clip(se, 1.0e-9, 1.0)
    term = 1.0 - (1.0 - se ** (1.0 / soil.m)) ** soil.m
    return soil.ks_m_per_s * se ** soil.pore_connectivity * term**2


def head_from_theta(
    theta: np.ndarray,
    soil: SoilProperties,
    theta_s_profile: Optional[np.ndarray] = None,
) -> np.ndarray:
    theta_s = theta_s_profile if theta_s_profile is not None else soil.theta_s
    theta = np.clip(theta, soil.theta_r + 1.0e-12, theta_s - 1.0e-12)
    se = (theta - soil.theta_r) / (theta_s - soil.theta_r)
    suction = ((se ** (-1.0 / soil.m) - 1.0) ** (1.0 / soil.n)) / soil.alpha_per_m
    return np.where(se >= 0.999999, 0.0, -suction)


def read_config(config_path: Path) -> tuple[SoilProperties, ColumnConfig, SimulationConfig]:
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    soil = SoilProperties(**raw["soil"])
    column = ColumnConfig(**raw["column"])
    simulation = SimulationConfig(**raw["simulation"])
    return soil, column, simulation


def read_xray_porosity(csv_path: Path) -> pd.DataFrame:
    """Read a depth–porosity profile from an X-ray scanner CSV file.

    The CSV must contain at least two columns:

    * ``depth_m`` – sample depth below the soil surface in metres (non-negative,
      monotonically increasing).
    * ``porosity`` – total porosity at that depth (dimensionless, 0 < porosity < 1).

    Additional columns are allowed and will be ignored.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with ``depth_m`` and ``porosity`` columns, sorted by
        depth.
    """
    df = pd.read_csv(csv_path)

    required = {"depth_m", "porosity"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"X-ray porosity CSV '{csv_path}' is missing required columns: {sorted(missing)}. "
            "Expected columns: depth_m, porosity."
        )

    df = df[["depth_m", "porosity"]].dropna().sort_values("depth_m").reset_index(drop=True)

    if len(df) < 2:
        raise ValueError(
            f"X-ray porosity CSV '{csv_path}' must contain at least 2 valid rows."
        )

    if (df["depth_m"] < 0).any():
        raise ValueError("depth_m values must be non-negative.")

    if not (df["porosity"].between(0.0, 1.0, inclusive="neither")).all():
        bad = df.loc[~df["porosity"].between(0.0, 1.0, inclusive="neither"), "porosity"].values
        raise ValueError(
            f"porosity values must be strictly between 0 and 1. Found out-of-range values: {bad}."
        )

    print(
        f"Read {len(df)} depth–porosity measurements from '{csv_path.name}' "
        f"(depth range {df['depth_m'].min():.3f}–{df['depth_m'].max():.3f} m, "
        f"porosity range {df['porosity'].min():.3f}–{df['porosity'].max():.3f})."
    )
    return df


def build_porosity_profile(
    porosity_df: pd.DataFrame,
    depth_m: np.ndarray,
    soil: SoilProperties,
) -> np.ndarray:
    """Interpolate X-ray porosity measurements onto the column node depths.

    Measured porosity values are linearly interpolated onto the column grid.
    Depths shallower than the shallowest measurement, or deeper than the deepest
    measurement, are filled by nearest-neighbour extrapolation (i.e. the first or
    last measured value is used).

    The interpolated values are used as per-layer ``theta_s`` (saturated water
    content ≈ total porosity) and are clipped to be strictly greater than
    ``soil.theta_r`` to maintain physical consistency.

    Parameters
    ----------
    porosity_df:
        DataFrame with ``depth_m`` and ``porosity`` columns as returned by
        :func:`read_xray_porosity`.
    depth_m:
        Node depths of the soil column (metres), as returned by
        :func:`build_column_geometry`.
    soil:
        Soil properties used to enforce ``theta_s > theta_r``.

    Returns
    -------
    np.ndarray
        Per-layer saturated water content (``theta_s``) profile, shape ``(nz,)``.
    """
    theta_s_profile = np.interp(
        depth_m,
        porosity_df["depth_m"].to_numpy(),
        porosity_df["porosity"].to_numpy(),
    )
    # Ensure theta_s remains physically larger than theta_r
    theta_s_profile = np.maximum(theta_s_profile, np.asarray(soil.theta_r) + 1.0e-4)
    return theta_s_profile


def _process_forcing_df(forcing: pd.DataFrame, default_dt_hours: float, source_name: str = "<dataframe>") -> pd.DataFrame:
    """Add ``dt_seconds`` and ``timestamp`` columns to a forcing DataFrame in-place."""
    expected = {"rainfall_mm_h", "pet_mm_h"}
    missing = expected.difference(forcing.columns)
    if missing:
        raise ValueError(f"Forcing data is missing required columns: {sorted(missing)}")

    if "timestamp" in forcing.columns:
        forcing["timestamp"] = pd.to_datetime(forcing["timestamp"], utc=True)
        dt_seconds = (forcing["timestamp"].shift(-1) - forcing["timestamp"]).dt.total_seconds()
        fallback_dt_s = default_dt_hours * 3600.0
        positive_dt = dt_seconds[dt_seconds > 0]
        inferred_dt_s = float(positive_dt.median()) if not positive_dt.empty else fallback_dt_s
        invalid = dt_seconds <= 0
        invalid_count = int(invalid.fillna(False).sum())
        if invalid_count > 0:
            print(
                "Warning: found "
                f"{invalid_count} non-positive timestamp interval(s) in {source_name}; "
                f"replacing with {inferred_dt_s:.1f} s."
            )
        dt_seconds = dt_seconds.where(dt_seconds > 0, inferred_dt_s)
        forcing["dt_seconds"] = dt_seconds.fillna(inferred_dt_s)
    elif "dt_hours" in forcing.columns:
        forcing["dt_seconds"] = forcing["dt_hours"] * 3600.0
        forcing["timestamp"] = pd.NaT
    else:
        forcing["dt_seconds"] = default_dt_hours * 3600.0
        forcing["timestamp"] = pd.NaT

    if np.any(forcing["dt_seconds"] <= 0):
        raise ValueError("All forcing time steps must have positive duration.")

    return forcing


def read_forcing(forcing_csv: Path, default_dt_hours: float) -> pd.DataFrame:
    forcing = pd.read_csv(forcing_csv)
    return _process_forcing_df(forcing, default_dt_hours, source_name=forcing_csv.name)


def build_column_geometry(nz: int, dz_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return layer indices and the depth of each layer centre (m)."""
    return np.arange(nz), richards.layer_centres(nz, dz_m)


def run_simulation(
    soil: SoilProperties,
    column: ColumnConfig,
    sim: SimulationConfig,
    forcing: pd.DataFrame,
    output_dir: Optional[Path] = None,
    vegetation: Optional[VegetationType] = None,
    porosity_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the soil column through a forcing series.

    Returns ``(profiles, diagnostics)``.  With *output_dir* the same tables and
    a heatmap are also written to disk.  Rates in the diagnostics are averages
    over each forcing step, so rate times ``duration_hours`` gives the total.
    """
    nz, dz = column.nz, column.dz_m
    _, depth_m = build_column_geometry(nz, dz)

    if porosity_df is not None:
        theta_s = build_porosity_profile(porosity_df, depth_m, soil)
        print(
            f"X-ray porosity profile applied: theta_s range "
            f"{theta_s.min():.3f}–{theta_s.max():.3f} "
            f"(base soil theta_s = {np.mean(soil.theta_s):.3f})."
        )
        soil = replace(soil, theta_s=theta_s)
    if vegetation is not None:
        print(
            f"Vegetation: {vegetation.name} "
            f"(rooting depth {vegetation.rooting_depth_m:.2f} m, "
            f"PET scale {vegetation.pet_scale:.2f})"
        )

    lower_value = sim.boundary_value(nz * dz)
    slope_factor = np.sin(np.deg2rad(sim.slope_angle_deg)) / max(sim.hillslope_flow_path_m, 1.0e-9)
    roots = richards.root_fractions(nz, dz, vegetation.rooting_depth_m if vegetation else 0.0)
    stress = vegetation.stress_heads_m if vegetation else VegetationType("", 0.0).stress_heads_m
    theta_s_layers = np.broadcast_to(soil.theta_s, (nz,))

    land = land_surface.LandSurface([vegetation], sim)
    head = sim.initial_heads(depth_m)
    storage = richards.storage_m(head, soil, dz, sim.specific_storage_per_m)
    pond = 0.0
    elapsed_s = 0.0
    infiltrated_m = 0.0
    profiles: list[pd.DataFrame] = []
    diagnostics_rows: list[dict[str, float]] = []
    to_mm_h = 1000.0 * 3600.0

    for i, row in forcing.iterrows():
        duration_s = float(row["dt_seconds"])
        rain = float(row["rainfall_mm_h"])
        pet = float(row["pet_mm_h"])
        timestamp = row["timestamp"] if "timestamp" in forcing.columns else pd.NaT

        # Leaves and sealed ground take their share of the rain first
        held_before = float(land.storage_m()[0])
        top = land.step([max(rain, 0.0) / to_mm_h], [max(pet, 0.0) / to_mm_h], duration_s)
        interception_evap = float(top.interception_evaporation_m[0])
        sealed_evap = float(top.sealed_evaporation_m[0])
        sealed_runoff = float(top.sealed_runoff_m[0] + top.storm_drain_m[0])

        # Standing water evaporates next; the rest of the demand acts on soil and plants
        demand = float(top.open_demand[0])
        pond_evap = min(pond, demand * duration_s)
        pond_start, pond = pond, pond - pond_evap
        left = max(demand - pond_evap / duration_s, 0.0)

        step = richards.advance(
            head, soil, dz, duration_s,
            rain_m_per_s=float(top.ground_rain_m[0]) / duration_s,
            soil_evaporation_demand_m_per_s=left * float(top.soil_factor[0]),
            transpiration_demand_m_per_s=left * float(top.plant_factor[0]),
            root_share=roots, stress_heads_m=stress,
            ponded_m=pond, max_ponding_m=sim.max_ponding_m,
            slope_factor_per_m=slope_factor,
            lower_boundary=sim.lower_boundary, lower_value=lower_value,
            max_substep_s=sim.max_substep_seconds, min_substep_s=sim.min_substep_seconds,
            dtheta_target=sim.max_dtheta_per_substep,
            specific_storage_per_m=sim.specific_storage_per_m,
            open_share=float(land.open_share[0]),
        )
        head, pond = step.head_m, step.ponded_m
        elapsed_s += duration_s
        infiltrated_m += step.infiltration_m
        new_storage = richards.storage_m(head, soil, dz, sim.specific_storage_per_m)
        storage_change = new_storage - storage + pond - pond_start + float(land.storage_m()[0]) - held_before
        storage = new_storage
        aet = step.soil_evaporation_m + step.transpiration_m + pond_evap + interception_evap + sealed_evap
        runoff = step.runoff_m + sealed_runoff
        balance_error = (
            max(rain, 0.0) / to_mm_h * duration_s - aet - runoff - step.drainage_m - step.lateral_out_m - storage_change
        )

        profiles.append(pd.DataFrame({
            "step": i, "time_hours": elapsed_s / 3600.0, "timestamp": timestamp,
            "depth_m": depth_m, "theta": theta_from_head(head, soil), "theta_s": theta_s_layers,
            "head_m": head, "conductivity_m_per_s": hydraulic_conductivity(head, soil),
        }))
        rate = to_mm_h / duration_s
        diagnostics_rows.append({
            "step": i,
            "time_hours": elapsed_s / 3600.0,
            "timestamp": timestamp,
            "duration_hours": duration_s / 3600.0,
            "slope_angle_deg": sim.slope_angle_deg,
            "rainfall_mm_h": rain,
            "pet_mm_h": pet,
            "aet_mm_h": aet * rate,
            "transpiration_mm_h": step.transpiration_m * rate,
            "soil_evaporation_mm_h": (step.soil_evaporation_m + pond_evap) * rate,
            "interception_mm_h": interception_evap * rate,
            "sealed_evaporation_mm_h": sealed_evap * rate,
            "infiltration_mm_h": step.infiltration_m * rate,
            "runoff_mm_h": runoff * rate,
            "sealed_runoff_mm_h": sealed_runoff * rate,
            "cumulative_infiltration_mm": infiltrated_m * 1000.0,
            "surface_net_downward_flux_mm_h": (step.infiltration_m - step.soil_evaporation_m) * rate,
            "bottom_drainage_mm_h": step.drainage_m * rate,
            "lateral_throughflow_mm_h": step.lateral_out_m * rate,
            "ponded_mm": pond * 1000.0,
            "leaf_water_mm": float(land.canopy_store[0]) * 1000.0,
            "water_table_depth_m": richards.water_table_depth(head, dz),
            "storage_change_mm": storage_change * 1000.0,
            "balance_error_mm": balance_error * 1000.0,
        })

    profile_df = pd.concat(profiles, ignore_index=True)
    diagnostics_df = pd.DataFrame(diagnostics_rows)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        profile_csv = output_dir / "soil_moisture_profiles.csv"
        diagnostics_csv = output_dir / "water_balance_diagnostics.csv"
        profile_df.to_csv(profile_csv, index=False)
        diagnostics_df.to_csv(diagnostics_csv, index=False)
        plot_moisture_heatmap(profile_df, diagnostics_df, output_dir / "moisture_heatmap.png")
        print(f"Wrote profile output: {profile_csv}")
        print(f"Wrote diagnostics output: {diagnostics_csv}")
        print(f"Wrote visualization: {output_dir / 'moisture_heatmap.png'}")
    return profile_df, diagnostics_df


def plot_moisture_heatmap(
    profile_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    output_png: Path,
) -> None:
    pivot = profile_df.pivot(index="depth_m", columns="time_hours", values="theta").sort_index(ascending=True)
    mean_theta = profile_df.groupby("time_hours", as_index=False)["theta"].mean()

    import matplotlib.pyplot as plt

    fig, (ax_rain, ax_runoff, ax_lateral, ax_mean, ax_moisture) = plt.subplots(
        nrows=5,
        ncols=1,
        figsize=(12, 6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 4], "hspace": 0.08},
    )

    rain_x = diagnostics_df["time_hours"].to_numpy(dtype=float)
    rain_y = diagnostics_df["rainfall_mm_h"].to_numpy(dtype=float)
    ax_rain.step(rain_x, rain_y, where="post", color="#1f77b4", linewidth=1.8)
    ax_rain.fill_between(rain_x, rain_y, step="post", alpha=0.25, color="#1f77b4")
    ax_rain.set_ylabel("Rain\n(mm/h)")
    ax_rain.set_title("Rainfall, Runoff, Lateral Throughflow, and Soil Moisture Evolution")
    ax_rain.grid(True, axis="y", alpha=0.25)

    runoff_y = diagnostics_df["runoff_mm_h"].to_numpy(dtype=float)
    ax_runoff.step(rain_x, runoff_y, where="post", color="#d62728", linewidth=1.8)
    ax_runoff.fill_between(rain_x, runoff_y, step="post", alpha=0.2, color="#d62728")
    ax_runoff.set_ylabel("Runoff\n(mm/h)")
    ax_runoff.grid(True, axis="y", alpha=0.25)

    lateral_y = diagnostics_df["lateral_throughflow_mm_h"].to_numpy(dtype=float)
    ax_lateral.plot(rain_x, lateral_y, color="#9467bd", linewidth=1.8)
    ax_lateral.fill_between(rain_x, lateral_y, alpha=0.2, color="#9467bd")
    ax_lateral.set_ylabel("Lateral\n(mm/h)")
    ax_lateral.grid(True, axis="y", alpha=0.25)

    mean_x = mean_theta["time_hours"].to_numpy(dtype=float)
    mean_y = mean_theta["theta"].to_numpy(dtype=float)
    ax_mean.plot(mean_x, mean_y, color="#2ca02c", linewidth=1.8)
    ax_mean.set_ylabel("Mean\ntheta")
    ax_mean.grid(True, axis="y", alpha=0.25)

    mesh = ax_moisture.pcolormesh(
        pivot.columns.values,
        pivot.index.values,
        pivot.values,
        shading="auto",
        cmap="YlGnBu",
    )
    ax_moisture.invert_yaxis()
    ax_moisture.set_xlabel("Time (hours)")
    ax_moisture.set_ylabel("Depth (m)")
    cbar = plt.colorbar(mesh, ax=ax_moisture)
    cbar.set_label("Volumetric moisture, theta (-)")
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


OPENMETEO_HOURLY = "temperature_2m,precipitation,et0_fao_evapotranspiration"


def _openmeteo_pet(timestamps, temp_c, et0, lat: float, lon: float) -> np.ndarray:
    """PET (mm/h): Open-Meteo's FAO-56 reference ET where it is supplied,
    otherwise Hargreaves–Samani from the temperature."""
    from pet import hargreaves_hourly

    fallback = hargreaves_hourly(timestamps, temp_c, lat, lon)
    if et0 is None or len(et0) != len(fallback):
        return fallback
    et0 = pd.to_numeric(pd.Series(et0), errors="coerce").to_numpy(dtype=float)
    return np.maximum(np.where(np.isfinite(et0), et0, fallback), 0.0)


def _openmeteo_hourly_frame(hourly: dict, lat: float, lon: float, suffix: str = "") -> pd.DataFrame:
    """Convert an Open-Meteo ``hourly`` block to a forcing DataFrame."""
    ts = pd.to_datetime(hourly.get("time", []), utc=True)

    def column(name):
        values = hourly.get(name + suffix)
        return None if values is None else pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce")

    n = len(ts)
    rain = column("precipitation")
    temp = column("temperature_2m")
    temp = pd.Series(np.zeros(n)) if temp is None else temp.interpolate(limit_direction="both").fillna(0.0)
    if n == 0:
        return pd.DataFrame(columns=["timestamp", "rainfall_mm_h", "pet_mm_h"])
    return pd.DataFrame({
        "timestamp": ts,
        "rainfall_mm_h": np.zeros(n) if rain is None else rain.fillna(0.0).to_numpy(float),
        "pet_mm_h": _openmeteo_pet(ts, temp.to_numpy(float),
                                   column("et0_fao_evapotranspiration"), lat, lon),
    })


def fetch_openmeteo_forcing(
    lat: float,
    lon: float,
    historical_days: int = 1,
    forecast_days: Optional[int] = None,
) -> pd.DataFrame:
    """Fetch hourly observed + forecast forcing from the Open-Meteo API (no API key required).

    Returns a DataFrame with columns ``timestamp``, ``rainfall_mm_h``, and
    ``pet_mm_h`` compatible with :func:`read_forcing`.

    The function combines:
    * Up to ``historical_days`` days of past observed data via the Open-Meteo
      Historical Weather API (``/v1/archive``).
    * Up to 16 days of hourly forecast from the Open-Meteo Forecast API
      (``/v1/forecast``).

    PET is Open-Meteo's hourly FAO-56 Penman–Monteith reference ET.  Hours
    without it fall back to Hargreaves–Samani (temperature only).

    Parameters
    ----------
    lat:
        Site latitude in decimal degrees.
    lon:
        Site longitude in decimal degrees.
    historical_days:
        Number of past days to fetch from the historical archive (1–100).
        Defaults to 1 (yesterday only).
    forecast_days:
        Number of forecast days to request (0–16). ``None`` uses the API
        default (7 days); ``0`` skips the forecast request.
    """
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "The 'requests' package is required for Open-Meteo integration. "
            "Install it with: pip install requests"
        ) from exc

    from datetime import datetime, timezone, timedelta

    historical_days = max(1, min(int(historical_days), 100))

    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

    frames: list[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # 1.  Forecast data (hourly, up to 16 days ahead)
    # ------------------------------------------------------------------
    params_forecast = {
        "latitude": lat,
        "longitude": lon,
        "hourly": OPENMETEO_HOURLY,
        "timezone": "UTC",
    }
    fc: dict = {}
    if forecast_days is not None:
        params_forecast["forecast_days"] = max(0, min(int(forecast_days), 16))
    if forecast_days is None or forecast_days > 0:
        resp = requests.get(FORECAST_URL, params=params_forecast, timeout=30)
        resp.raise_for_status()
        fc = resp.json()

    frames.append(_openmeteo_hourly_frame(fc.get("hourly", {}), lat, lon))

    # ------------------------------------------------------------------
    # 2.  Historical observed data via the archive endpoint
    # ------------------------------------------------------------------
    now_utc = datetime.now(timezone.utc)
    end_date = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (now_utc - timedelta(days=historical_days)).strftime("%Y-%m-%d")

    try:
        params_hist = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": OPENMETEO_HOURLY,
            "timezone": "UTC",
        }
        resp_hist = requests.get(ARCHIVE_URL, params=params_hist, timeout=30)
        resp_hist.raise_for_status()
        hist = resp_hist.json()

        frames.append(_openmeteo_hourly_frame(hist.get("hourly", {}), lat, lon))
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not fetch historical weather data from Open-Meteo archive: {exc}")

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise ValueError("Open-Meteo returned no usable data.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)

    print(
        f"Fetched {len(df)} hourly records from Open-Meteo "
        f"({df['timestamp'].min()} – {df['timestamp'].max()})"
    )
    return df


def fetch_openmeteo_forcing_multi(
    lats: list[float],
    lons: list[float],
    past_days: int = 7,
    forecast_days: int = 7,
) -> list[pd.DataFrame]:
    """Fetch recent observed + forecast hourly forcing for several points at once.

    Uses a single Open-Meteo Forecast API request with comma-separated
    coordinates.  ``past_days`` (0–92) returns the most recent days of
    model-analysed weather, so no separate archive request is needed.

    Returns one DataFrame per point (same order as the inputs), each with
    ``timestamp``, ``rainfall_mm_h`` and ``pet_mm_h`` columns compatible with
    :func:`read_forcing`.  PET is handled as in
    :func:`fetch_openmeteo_forcing`.
    """
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "The 'requests' package is required for Open-Meteo integration. "
            "Install it with: pip install requests"
        ) from exc

    if len(lats) != len(lons) or not lats:
        raise ValueError("lats and lons must be non-empty and the same length.")

    params = {
        "latitude": ",".join(f"{v:.5f}" for v in lats),
        "longitude": ",".join(f"{v:.5f}" for v in lons),
        "hourly": OPENMETEO_HOURLY,
        "timezone": "UTC",
        "past_days": max(0, min(int(past_days), 92)),
        "forecast_days": max(0, min(int(forecast_days), 16)),
    }
    resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(lats):
        raise ValueError(
            f"Open-Meteo returned {len(locations)} locations for {len(lats)} requested points."
        )

    frames: list[pd.DataFrame] = []
    for lat, lon, loc in zip(lats, lons, locations):
        df = _openmeteo_hourly_frame(loc.get("hourly", {}), lat, lon)
        if df.empty:
            raise ValueError("Open-Meteo returned no usable data.")
        frames.append(df)

    print(
        f"Fetched {len(frames[0])} hourly records for {len(frames)} point(s) from Open-Meteo "
        f"({frames[0]['timestamp'].min()} – {frames[0]['timestamp'].max()})"
    )
    return frames


def fetch_openmeteo_ensemble_forcing(
    lat: float,
    lon: float,
    historical_days: int = 1,
    forecast_days: int = 16,
    model: str = "icon_seamless",
    max_members: Optional[int] = None,
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    """Fetch an ensemble of future forecasts (+ one shared historical record) from Open-Meteo.

    Combines:
    * Up to ``historical_days`` days of past *observed* data via the Open-Meteo
      Historical Weather API (``/v1/archive``) — identical for every member,
      since the past is already known and only the future is uncertain.
    * Up to ``forecast_days`` days of hourly *ensemble* forecast from the
      Open-Meteo Ensemble API (``/v1/ensemble``), which runs the same weather
      model many times from slightly perturbed initial conditions/physics to
      sample forecast uncertainty (e.g. ``icon_seamless`` gives 1 control run
      + ~40 perturbed members; ``gfs_seamless`` gives 1 control run + 30).

    Parameters
    ----------
    lat, lon:
        Site coordinates in decimal degrees.
    historical_days:
        Number of past days to fetch from the historical archive (1-100).
    forecast_days:
        Number of future days to fetch from the ensemble forecast (1-35,
        model-dependent).
    model:
        Open-Meteo ensemble model name, e.g. ``"icon_seamless"`` (default),
        ``"gfs_seamless"``, ``"ecmwf_ifs025"``, ``"gem_global"``.
    max_members:
        If set, only simulate the control run plus this many perturbed
        members (keeps runtime manageable). ``None`` uses every member the
        model provides.

    Returns
    -------
    tuple[dict[str, pd.DataFrame], pd.Timestamp]
        A dict keyed by member name (``"control"``, ``"member01"``,
        ``"member02"``, …), each a DataFrame with ``timestamp``,
        ``rainfall_mm_h``, ``pet_mm_h`` spanning the historical window
        through the forecast horizon — compatible with :func:`read_forcing`.
        All members share the same historical portion; only the forecast
        portion differs. The second element is the timestamp where the
        shared history ends and the per-member forecast begins (useful for
        marking the boundary on a plot — note that individual members can
        still agree exactly for a while after this point if the forecast
        happens to be dry/calm across the ensemble).
    """
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "The 'requests' package is required for Open-Meteo integration. "
            "Install it with: pip install requests"
        ) from exc

    from datetime import datetime, timezone, timedelta

    historical_days = max(1, min(int(historical_days), 100))
    forecast_days = max(1, min(int(forecast_days), 35))

    ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


    # ------------------------------------------------------------------
    # 1.  Historical observed data (shared across all members)
    # ------------------------------------------------------------------
    hist_df = pd.DataFrame()
    now_utc = datetime.now(timezone.utc)
    end_date = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (now_utc - timedelta(days=historical_days)).strftime("%Y-%m-%d")
    try:
        params_hist = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": OPENMETEO_HOURLY,
            "timezone": "UTC",
        }
        resp_hist = requests.get(ARCHIVE_URL, params=params_hist, timeout=30)
        resp_hist.raise_for_status()
        hist = resp_hist.json()
        hist_df = _openmeteo_hourly_frame(hist.get("hourly", {}), lat, lon)
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not fetch historical weather data from Open-Meteo archive: {exc}")

    if not hist_df.empty:
        hist_df = hist_df.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2.  Ensemble forecast: same model run many times from perturbed
    #     initial conditions to sample forecast uncertainty.
    # ------------------------------------------------------------------
    params_fc = {
        "latitude": lat,
        "longitude": lon,
        "hourly": OPENMETEO_HOURLY,
        "models": model,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    resp_fc = requests.get(ENSEMBLE_URL, params=params_fc, timeout=30)
    resp_fc.raise_for_status()
    fc = resp_fc.json()
    hourly_fc = fc.get("hourly", {})
    times_fc = hourly_fc.get("time", [])
    if not times_fc:
        raise ValueError(f"Open-Meteo ensemble API returned no data for model '{model}'.")

    # Member suffixes: "" is the unperturbed control run, "_member01",
    # "_member02", ... are the perturbed ensemble members.
    member_suffixes = [""] + sorted(
        {
            key[len("temperature_2m"):]
            for key in hourly_fc
            if key.startswith("temperature_2m_member")
        },
        key=lambda s: int(s.rsplit("member", 1)[1]),
    )
    if max_members is not None:
        member_suffixes = member_suffixes[:1] + member_suffixes[1 : 1 + max(0, int(max_members))]

    ts_fc = [pd.Timestamp(t, tz="UTC") for t in times_fc]

    forcing_by_member: dict[str, pd.DataFrame] = {}
    for suffix in member_suffixes:
        member_name = "control" if suffix == "" else suffix.lstrip("_")
        fc_df = _openmeteo_hourly_frame(hourly_fc, lat, lon, suffix=suffix)

        combined = pd.concat([hist_df, fc_df], ignore_index=True) if not hist_df.empty else fc_df
        combined = combined.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)
        forcing_by_member[member_name] = combined

    n_members = len(forcing_by_member)
    n_hours = len(next(iter(forcing_by_member.values())))
    forecast_start = ts_fc[0]
    print(
        f"Fetched {n_members} ensemble members ({model}) x {n_hours} hourly records from Open-Meteo "
        f"(history from {start_date}, forecast from {forecast_start.date()} to {ts_fc[-1].date()})"
    )
    return forcing_by_member, forecast_start


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate vertical soil-water flow with Richards equation.")
    parser.add_argument(
        "--soil-config",
        type=Path,
        default=Path("soil_properties_example.json"),
        help="Path to JSON file with soil, column, and simulation settings.",
    )
    parser.add_argument(
        "--forcing-csv",
        type=Path,
        default=None,
        help=(
            "Path to forcing CSV with rainfall_mm_h, pet_mm_h, and optional timestamp or dt_hours. "
            "Mutually exclusive with --openmeteo-lat/--openmeteo-lon."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write CSV and plot outputs.",
    )

    # Vegetation options
    veg_names = sorted(VEGETATION_LIBRARY.keys())
    parser.add_argument(
        "--vegetation",
        type=str,
        default=None,
        choices=veg_names,
        metavar="TYPE",
        help=(
            "Optional vegetation type for root-zone water uptake. "
            f"Available types: {', '.join(veg_names)}."
        ),
    )
    parser.add_argument(
        "--list-vegetation",
        action="store_true",
        help="Print available vegetation types with their rooting depths and exit.",
    )

    # Open-Meteo options
    om_group = parser.add_argument_group("Open-Meteo forcing (alternative to --forcing-csv)")
    om_group.add_argument(
        "--openmeteo-lat",
        type=float,
        default=None,
        metavar="LAT",
        help="Site latitude in decimal degrees. Fetches observed + 16-day forecast from Open-Meteo (no API key required).",
    )
    om_group.add_argument(
        "--openmeteo-lon",
        type=float,
        default=None,
        metavar="LON",
        help="Site longitude in decimal degrees (required with --openmeteo-lat).",
    )
    om_group.add_argument(
        "--openmeteo-historical-days",
        type=int,
        default=1,
        metavar="DAYS",
        help=(
            "Number of past days to fetch from the Open-Meteo archive (1–100). "
            "Default: 1 (yesterday only)."
        ),
    )

    # X-ray porosity options
    parser.add_argument(
        "--xray-porosity-csv",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Path to a CSV file from an X-ray scanner with columns 'depth_m' and 'porosity'. "
            "The porosity values are linearly interpolated onto the column grid and used as "
            "per-layer saturated water content (theta_s), overriding the uniform value in the "
            "soil config."
        ),
    )

    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)

    if args.list_vegetation:
        print(f"{'Name':<25} {'Rooting depth (m)':>18} {'PET scale':>10}  Description")
        print("-" * 80)
        for name, veg in sorted(VEGETATION_LIBRARY.items()):
            print(f"{name:<25} {veg.rooting_depth_m:>18.2f} {veg.pet_scale:>10.2f}  {veg.description}")
        return

    soil, column, sim = read_config(args.soil_config)

    # Resolve vegetation
    vegetation: Optional[VegetationType] = None
    if args.vegetation is not None:
        vegetation = VEGETATION_LIBRARY[args.vegetation]

    # Resolve X-ray porosity profile
    porosity_df: Optional[pd.DataFrame] = None
    if args.xray_porosity_csv is not None:
        porosity_df = read_xray_porosity(args.xray_porosity_csv)

    # Resolve forcing source
    if args.openmeteo_lat is not None or args.openmeteo_lon is not None:
        resolved_lat = args.openmeteo_lat if args.openmeteo_lat is not None else sim.latitude
        resolved_lon = args.openmeteo_lon if args.openmeteo_lon is not None else sim.longitude
        if resolved_lat is None or resolved_lon is None:
            raise SystemExit(
                "Error: latitude and longitude are required when using Open-Meteo forcing. "
                "Provide them via --openmeteo-lat/--openmeteo-lon or as 'latitude'/'longitude' "
                "in the simulation config JSON."
            )
        if args.forcing_csv is not None:
            raise SystemExit(
                "Error: --forcing-csv and --openmeteo-lat/--openmeteo-lon are mutually exclusive."
            )
        forcing = fetch_openmeteo_forcing(
            lat=resolved_lat,
            lon=resolved_lon,
            historical_days=args.openmeteo_historical_days,
        )
        forcing = _process_forcing_df(forcing, sim.default_dt_hours, source_name="Open-Meteo")
    else:
        forcing_csv = args.forcing_csv if args.forcing_csv is not None else Path("forcing_example.csv")
        forcing = read_forcing(forcing_csv, sim.default_dt_hours)

    run_simulation(soil, column, sim, forcing, args.output_dir, vegetation=vegetation, porosity_df=porosity_df)


if __name__ == "__main__":
    main()
