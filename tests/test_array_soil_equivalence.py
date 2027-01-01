"""Per-layer (array) soil properties must reproduce the scalar path exactly
when every layer has the same value, and run stably when they differ."""

import numpy as np
import pandas as pd

import richards
from simulate_soil_column import (
    ColumnConfig,
    SimulationConfig,
    SoilProperties,
    VEGETATION_LIBRARY,
    run_simulation,
    theta_from_head,
)

NZ, DZ = 20, 0.05
SCALAR = (0.078, 0.43, 3.6, 1.56, 2.89e-6, 0.5)
SIM = dict(initial_head_m=-1.0, slope_angle_deg=5.0, hillslope_flow_path_m=50.0)
GRASS = VEGETATION_LIBRARY["grass"]


def _arrays(values):
    return tuple(np.full(NZ, v) for v in values)


def _cell(soil_tuple, rain=12.0):
    return richards.advance(
        np.full(NZ, -1.0), SoilProperties(*soil_tuple), DZ, 3600.0, rain_m_per_s=rain / 3.6e6,
        transpiration_demand_m_per_s=0.2 / 3.6e6,
        root_share=richards.root_fractions(NZ, DZ, GRASS.rooting_depth_m),
        stress_heads_m=GRASS.stress_heads_m, slope_factor_per_m=0.0017)


def test_uniform_array_matches_scalar():
    a, b = _cell(SCALAR), _cell(_arrays(SCALAR))
    np.testing.assert_array_equal(a.head_m, b.head_m)
    assert (a.runoff_m, a.lateral_out_m, a.drainage_m) == (b.runoff_m, b.lateral_out_m, b.drainage_m)


def test_run_simulation_uniform_array_matches_scalar(tmp_path):
    forcing = pd.DataFrame({
        "rainfall_mm_h": [0.0, 8.0, 20.0, 1.0, 0.0],
        "pet_mm_h": [0.2, 0.1, 0.0, 0.2, 0.3],
        "dt_seconds": [3600.0] * 5,
    })
    col = ColumnConfig(nz=NZ, dz_m=DZ)
    sim = SimulationConfig(**SIM)
    run_simulation(SoilProperties(*SCALAR), col, sim, forcing.copy(), tmp_path / "s")
    run_simulation(SoilProperties(*_arrays(SCALAR)), col, sim, forcing.copy(), tmp_path / "a")
    for name in ("soil_moisture_profiles.csv", "water_balance_diagnostics.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / "s" / name), pd.read_csv(tmp_path / "a" / name),
            check_exact=False, rtol=1e-12,
        )


def test_depth_varying_column_is_finite_and_conserves_bounds():
    depth = np.arange(NZ) * DZ
    soil = (
        np.full(NZ, 0.05),
        0.45 - 0.1 * depth,                  # porosity decreasing with depth
        np.full(NZ, 3.6),
        np.full(NZ, 1.5),
        1e-5 * np.exp(-depth / 0.3),         # Ks decaying with depth
        np.full(NZ, 0.5),
    )
    r = _cell(soil, rain=30.0)
    theta = theta_from_head(r.head_m, SoilProperties(*soil))
    assert np.all(np.isfinite(theta))
    assert np.all(theta <= soil[1]) and np.all(theta >= soil[0])
    assert r.runoff_m >= 0.0 and r.lateral_out_m >= 0.0
