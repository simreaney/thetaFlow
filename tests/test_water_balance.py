"""The full water balance must close, and must be closable from the outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate_soil_column import (
    ColumnConfig, SimulationConfig, SoilProperties, VEGETATION_LIBRARY, run_simulation,
)
from simulate_spatial import SpatialConfig, _generate_synthetic_dem, run_spatial_simulation

VEG_JSON = Path(__file__).resolve().parents[1] / "vegetation_types.json"
LOAM = SoilProperties(theta_r=0.078, theta_s=0.43, alpha_per_m=3.6, n=1.56, ks_m_per_s=2.89e-6)
FORCING = pd.DataFrame({
    "rainfall_mm_h": [0.0, 10.0, 30.0, 30.0, 0.0, 0.0],
    "pet_mm_h": [0.2, 0.1, 0.0, 0.1, 0.3, 0.3],
    "dt_seconds": [3600.0] * 6,
})


@pytest.mark.parametrize("veg", [None, "grass", "bare_soil"])
def test_column_csv_balance_closes(tmp_path, veg):
    sim = SimulationConfig(initial_head_m=-1.0, default_dt_hours=1.0, max_substep_seconds=60.0,
                           min_theta_buffer=0.002, slope_angle_deg=5.0, hillslope_flow_path_m=20.0)
    run_simulation(LOAM, ColumnConfig(20, 0.05), sim, FORCING.copy(), tmp_path,
                   vegetation=VEGETATION_LIBRARY[veg] if veg else None)
    d = pd.read_csv(tmp_path / "water_balance_diagnostics.csv")
    residual = (d.rainfall_mm_h - d.aet_mm_h - d.runoff_mm_h - d.bottom_drainage_mm_h
                - d.lateral_throughflow_mm_h) * d.duration_hours - d.storage_change_mm
    np.testing.assert_allclose(residual, 0.0, atol=1e-3)
    np.testing.assert_allclose(d.balance_error_mm, 0.0, atol=1e-3)


def test_bare_soil_uses_its_pet_scale(tmp_path):
    sim = SimulationConfig(initial_head_m=-0.5, default_dt_hours=1.0, max_substep_seconds=60.0,
                           min_theta_buffer=0.002, slope_angle_deg=0.0)
    forcing = pd.DataFrame({"rainfall_mm_h": [0.0] * 3, "pet_mm_h": [0.2] * 3, "dt_seconds": [3600.0] * 3})
    run_simulation(LOAM, ColumnConfig(20, 0.05), sim, forcing, tmp_path,
                   vegetation=VEGETATION_LIBRARY["bare_soil"])
    d = pd.read_csv(tmp_path / "water_balance_diagnostics.csv")
    np.testing.assert_allclose(d.aet_mm_h, 0.3 * 0.2, rtol=1e-6)


def test_spatial_balance_closes(tmp_path):
    cfg = SpatialConfig()
    cfg.column = ColumnConfig(10, 0.05)
    cfg.save_npy_arrays = False
    res = run_spatial_simulation(
        dem=_generate_synthetic_dem(5, 6, 50.0), landcover_codes=None, soil_codes=None,
        veg_json_path=VEG_JSON, soil_types_json_path=None, code_to_veg_name={},
        forcing_uniform=FORCING.copy(), forcing_gridded=None, cfg=cfg, output_dir=tmp_path,
        render_animations=False,
    )
    d = res["diagnostics"]
    np.testing.assert_allclose(d["balance_error_mm"], 0.0, atol=1e-3)
    assert d["rainfall_mm"].sum() == pytest.approx(70.0)
    assert d["soil_et_mm"].sum() > 0.0 and d["drainage_mm"].sum() > 0.0


def test_gpu_option_is_refused(tmp_path):
    with pytest.raises(ValueError, match="GPU"):
        run_spatial_simulation(
            dem=_generate_synthetic_dem(3, 3), landcover_codes=None, soil_codes=None,
            veg_json_path=VEG_JSON, soil_types_json_path=None, code_to_veg_name={},
            forcing_uniform=FORCING.copy(), forcing_gridded=None, cfg=SpatialConfig(),
            output_dir=tmp_path, use_gpu=True)
