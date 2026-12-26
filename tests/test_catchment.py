"""Checks of the flows between cells: water table, groundwater, channel, coupling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import catchment
import richards
from catchment import ChannelConfig, GroundwaterConfig
from simulate_soil_column import ColumnConfig, SimulationConfig, SoilProperties, _process_forcing_df
from simulate_spatial import SpatialConfig, load_spatial_config, run_spatial_simulation

VEG_JSON = Path(__file__).resolve().parents[1] / "vegetation_types.json"
LOAM = SoilProperties(0.078, 0.43, 3.6, 1.56, 2.89e-6)
SANDY = SoilProperties(0.065, 0.41, 7.5, 1.89, 1.23e-5)


def forcing(rain, pet=0.0, hours=1.0):
    rain = np.asarray(rain, float)
    return _process_forcing_df(pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(rain), freq=f"{int(hours * 60)}min"),
        "rainfall_mm_h": rain, "pet_mm_h": np.broadcast_to(pet, rain.shape)}), hours)


def valley(nrows=12, ncols=9, dx=50.0, side=0.05, down=0.02):
    """V-shaped valley draining to the middle of the bottom row."""
    r, c = np.mgrid[0:nrows, 0:ncols]
    return 100.0 + (np.abs(c - ncols // 2) * side + (nrows - 1 - r) * down) * dx, (nrows - 1, ncols // 2)


def config(dx=50.0, **kw):
    sim = SimulationConfig(initial_water_table_depth_m=kw.pop("wt", 0.6),
                           lower_boundary=kw.pop("base", "no_flow"),
                           base_conductivity_m_per_s=kw.pop("base_k", None))
    return SpatialConfig(cell_size_m=dx, column=ColumnConfig(nz=20, dz_m=0.05), simulation=sim,
                         save_npy_arrays=False, **kw)


def run(tmp_path, dem, cfg, rain, soil=SANDY, pet=0.0, hours=1.0, **kw):
    kw = {"n_workers": 2, "verbose": False, **kw}
    return run_spatial_simulation(
        dem=dem, landcover_codes=None, soil_codes=None, veg_json_path=VEG_JSON, soil_types_json_path=None,
        code_to_veg_name={}, forcing_uniform=forcing(rain, pet, hours), forcing_gridded=None, cfg=cfg,
        output_dir=tmp_path, soil_list_override=[soil] * dem.size, **kw)


# --- Water table -----------------------------------------------------------

def _params(soil, ncell, nz):
    return [np.full((ncell, nz), v) for v in (
        soil.theta_r, soil.theta_s, soil.alpha_per_m, soil.n, soil.ks_m_per_s, soil.pore_connectivity)]


def _lateral(heads, z, soil, dz, dx, dt, multiplier=1.0, channel=None, stage=1.0, check=True):
    """One lateral step on a single row of cells; *heads* is updated."""
    ncell, nz = heads.shape
    out, chan, inn, seep = (np.zeros(ncell) for _ in range(4))
    before = _storage(heads, soil, dz) if check else 0.0
    assert catchment.lateral_flow(
        heads, z, *_params(soil, ncell, nz)[:5], 1e-4, dz, multiplier, np.ones(ncell, bool),
        np.zeros(ncell, bool) if channel is None else channel, np.full(ncell, stage), 1, ncell, dx, dt,
        out, chan, inn, seep)
    if not check:
        return out, chan, inn, seep
    np.testing.assert_allclose(_storage(heads, soil, dz) - before, inn - out - chan - seep, atol=1e-9)
    return out, chan, inn, seep


def _storage(heads, soil, dz):
    return np.array([richards.storage_m(h, soil, dz) for h in heads])


def test_lateral_flow_matches_darcy():
    nz, dz, dx = 20, 0.05, 50.0
    z = np.array([10.0, 9.0])
    start = np.tile(richards.layer_centres(nz, dz) - 0.4, (2, 1))      # 0.6 m saturated in both
    heads = start.copy()
    out, _, inn, _ = _lateral(heads, z, SANDY, dz, dx, 60.0)
    expected = SANDY.ks_m_per_s * 0.6 * 1.0 / dx**2 * 60.0           # T * dH/dx * width / area
    assert out[0] == pytest.approx(expected, rel=5e-3) and out[1] == 0.0
    assert inn[1] == pytest.approx(expected, rel=5e-3)
    np.testing.assert_array_equal(heads[0, :8], start[0, :8])          # soil above the table is untouched
    assert heads[0, -1] < start[0, -1] and heads[1, -1] > start[1, -1]


def test_no_lateral_flow_without_a_water_table_gradient():
    """Flow follows the water table, not the ground slope."""
    nz, dz = 20, 0.05
    centres = richards.layer_centres(nz, dz)
    level = np.stack([centres - 0.5, centres - 0.3])       # same water-table elevation
    assert np.abs(_lateral(level, np.array([10.2, 10.0]), SANDY, dz, 50.0, 3600.0)[0]).max() < 1e-12
    assert not _lateral(np.full((2, nz), -1.0), np.array([20.0, 0.0]), SANDY, dz, 50.0, 3600.0)[0].any()


@pytest.mark.parametrize("dt", [60.0, 3600.0, 86400.0])
def test_lateral_exchange_conserves_water_in_any_state(dt):
    rng = np.random.default_rng(3)
    nz, dz = 20, 0.05
    centres = richards.layer_centres(nz, dz)
    for soil in (LOAM, SANDY, SoilProperties(0.095, 0.41, 1.9, 1.31, 7.22e-7)):
        for multiplier in (1.0, 100.0, 1e4):
            heads = centres - rng.uniform(-0.2, 1.3, (30, 1)) - rng.uniform(0, 0.5, (30, nz)) * (centres < 0.4)
            # _lateral itself checks each column's balance
            _lateral(heads, rng.uniform(9, 11, 30), soil, dz, 10.0, dt, multiplier, rng.random(30) < 0.2)
            assert np.all(np.isfinite(heads))


def _drains(dt, hours, multiplier=40.0, rain=1.0, soil=SANDY, wet_hours=None, dx=5.0):
    """Recharge on a flat strip, 21 cells long, between two streams."""
    ncols, nz, dz = 21, 40, 0.05
    heads = np.tile(richards.layer_centres(nz, dz) - 1.0, (ncols, 1))
    channel = np.zeros(ncols, bool)
    channel[[0, -1]] = True
    zero, warm, totals = np.zeros(ncols), np.full(ncols, 60.0), np.zeros((ncols, richards.N_TOTALS))
    flow = 0.0
    for k in range(round(hours * 3600 / dt)):
        rate = rain / 3.6e6 if wet_hours is None or k * dt < wet_hours * 3600 else 0.0
        flow += _lateral(heads, np.full(ncols, 10.0), soil, dz, dx, dt, multiplier, channel, check=False)[1].sum()
        richards.advance_cells(
            np.arange(ncols), heads, dz, *_params(soil, ncols, nz), 1e-4, dt, np.full(ncols, rate), zero, zero,
            np.zeros((ncols, nz)), np.zeros((ncols, 4)), zero, 0.0, np.zeros((ncols, nz)), zero,
            richards.NO_FLOW, 0.0, 900.0, 1e-3, 0.01, warm, totals, np.ones(ncols))
    return heads[:, -1] + 0.5 * dz, flow


def test_water_table_between_two_streams_matches_analytical():
    """Steady recharge: Dupuit-Forchheimer ellipse."""
    h, _ = _drains(3600.0, 24 * 25)
    x = np.arange(21) * 5.0
    ratio = 1.0 / 3.6e6 / (SANDY.ks_m_per_s * 40.0)
    exact = np.sqrt(h[0] ** 2 + ratio * x * (x[-1] - x))
    assert h[10] - h[0] > 0.4
    np.testing.assert_allclose(h, exact, atol=0.03)     # layers are 0.05 m thick
    np.testing.assert_allclose(h, h[::-1], atol=0.01)


@pytest.mark.parametrize("multiplier, soil", [(40.0, SANDY), (400.0, SANDY), (100.0, LOAM)])
def test_drainage_does_not_depend_on_the_time_step(multiplier, soil):
    """The default 15-minute exchange is within a few per cent of a much finer one."""
    (h1, q1), (h2, q2) = (_drains(dt, 96, multiplier, 0.8, soil, wet_hours=48, dx=50.0) for dt in (900.0, 225.0))
    np.testing.assert_allclose(h1, h2, atol=0.02)
    assert q1 == pytest.approx(q2, rel=0.06)


def test_time_step_error_shrinks_with_the_step():
    q = [_drains(dt, 72, 100.0, 0.8, LOAM, wet_hours=48)[1] for dt in (3600.0, 900.0, 225.0)]
    assert abs(q[1] - q[2]) < 0.5 * abs(q[0] - q[2])


# --- Channel ---------------------------------------------------------------

def test_channel_routing_steady_state_and_mass():
    dem, outlet = valley()
    ch = catchment.Channel(dem, np.ones(dem.shape, bool), 50.0, ChannelConfig(True, threshold_km2=0.03), outlet)
    assert ch.mask[outlet] and 0 < ch.mask.sum() < dem.size
    assert (ch.reach_down < 0).sum() == 1
    assert np.all(ch.reach_down[ch.reach_down >= 0] > np.flatnonzero(ch.reach_down >= 0))  # upstream first
    assert np.all(ch.drains_to >= 0)
    inflow = np.full(ch.cells.size, 36.0)                  # 0.01 m3/s into each reach
    out = 0.0
    for _ in range(50):
        out += ch.route(inflow, 3600.0)
    q = ch.discharge
    assert q[ch.reach_at(outlet)] == pytest.approx(0.01 * ch.cells.size, rel=1e-6)
    # Normal depth: Q = w sqrt(S)/n * y^(5/3)
    depth = ch.volume / (ch.width * ch.length)
    np.testing.assert_allclose(ch.conveyance * depth ** (5 / 3), q, rtol=1e-6)
    assert out + ch.volume.sum() == pytest.approx(36.0 * ch.cells.size * 50, rel=1e-9)


def test_channel_delays_and_flattens_a_pulse():
    dem, outlet = valley(nrows=60, down=0.002)
    ch = catchment.Channel(dem, np.ones(dem.shape, bool), 50.0, ChannelConfig(True, 0.03), outlet)
    pulse = np.zeros(ch.cells.size)
    pulse[0] = 500.0
    top, bottom = [], []
    for k in range(200):
        ch.route(pulse if k == 0 else 0 * pulse, 300.0)
        top.append(ch.discharge[0])
        bottom.append(ch.discharge[ch.reach_at(outlet)])
    assert np.argmax(bottom) > np.argmax(top) and max(bottom) < max(top)


def test_groundwater_store_is_exact():
    s, q = catchment.drain_groundwater(np.array([0.1]), np.array([0.0]), 10 * 86400.0, 10.0)
    assert s[0] == pytest.approx(0.1 * np.exp(-1)) and s[0] + q[0] == pytest.approx(0.1)
    s = np.array([0.0])
    for _ in range(4000):
        s, q = catchment.drain_groundwater(s, np.array([1e-3]), 86400.0, 30.0)
    assert q[0] == pytest.approx(1e-3) and s[0] == pytest.approx(0.03, rel=0.02)


# --- Everything together ---------------------------------------------------

@pytest.fixture
def catchment_cfg():
    return config(base="limited_drainage", base_k=2e-8, lateral_ks_multiplier=20.0,
                  channel=ChannelConfig(True, threshold_km2=0.05),
                  groundwater=GroundwaterConfig(True, residence_days=20.0, initial_storage_mm=5.0))


def test_catchment_water_balance_and_gauges(tmp_path, catchment_cfg):
    dem, outlet = valley()
    rain = np.zeros(120)
    rain[5:20] = 6.0
    rain[60:64] = 25.0
    upstream = (outlet[0] - 5, outlet[1])
    res = run(tmp_path, dem, catchment_cfg, rain, pet=0.1, outlet=outlet, gauges={"up": upstream})
    d = res["diagnostics"]
    np.testing.assert_allclose(d["balance_error_mm"], 0.0, atol=1e-4)
    # Water leaves only by evaporation and through the outlet gauge
    assert d["surface_outflow_mm"].abs().max() < 1e-9 and d["groundwater_outflow_mm"].abs().max() < 1e-9
    q = d["discharge_outlet_m3_s"]
    area = dem.size * 2500.0
    assert (q * 3600).sum() / area * 1000 == pytest.approx(d["channel_outflow_mm"].sum(), rel=1e-9)
    assert (q > 0).all() and q[60:70].max() > 5 * q[55]    # responds to the storm
    assert 0 < d["discharge_up_m3_s"].sum() < q.sum()
    for part in ("overland_to_channel_mm", "lateral_to_channel_mm", "baseflow_mm"):
        assert d[part].sum() > 0


def test_wet_valley_bottom_and_seepage(tmp_path, catchment_cfg):
    """Water moves downslope: the valley floor ends wetter than the ridges."""
    dem, outlet = valley(side=0.1)
    cfg = config(lateral_ks_multiplier=100.0, wt=0.7)
    res = run(tmp_path, dem, cfg, np.full(240, 0.3))
    wt = res["water_table_depth_m"]
    assert np.nanmean(wt[:, 4]) < np.nanmean(wt[:, [0, 8]]) - 0.1
    np.testing.assert_allclose(res["diagnostics"]["balance_error_mm"], 0.0, atol=1e-4)


def test_restart_continues_the_same_run(tmp_path, catchment_cfg):
    dem, outlet = valley()
    rain = np.where(np.arange(48) % 24 < 6, 5.0, 0.0)
    whole = run(tmp_path, dem, catchment_cfg, rain, outlet=outlet)
    first = run(tmp_path, dem, catchment_cfg, rain[:24], outlet=outlet)
    second = run(tmp_path, dem, catchment_cfg, rain[24:], outlet=outlet, initial_state=first["state"])
    np.testing.assert_allclose(second["discharge_m3_s"]["outlet"], whole["discharge_m3_s"]["outlet"][24:], rtol=1e-9)


def test_thread_count_does_not_change_results(tmp_path, catchment_cfg):
    dem, outlet = valley()
    a, b = (run(tmp_path, dem, catchment_cfg, np.full(6, 10.0), outlet=outlet, n_workers=n) for n in (1, 4))
    np.testing.assert_array_equal(a["theta_layers_final"], b["theta_layers_final"])


@pytest.mark.parametrize("multiplier", [10.0, 1000.0])
def test_lateral_flow_is_stable(tmp_path, multiplier):
    """Regression: an explicit exchange made neighbouring water tables swing."""
    dem, outlet = valley(nrows=3, ncols=15, dx=5.0, side=0.0, down=0.0)
    cfg = config(dx=5.0, lateral_ks_multiplier=multiplier, wt=0.3)
    dem = dem + 0.05 * np.arange(15)
    wt = run(tmp_path, dem, cfg, np.full(200, 0.05))["water_table_depth_m"][1]
    wt = np.nan_to_num(wt, nan=1.0)
    # Water-table elevation rises steadily upslope, to a tenth of a layer (swings were metres)
    assert np.all(np.diff(dem[1] - wt) > -5e-3)


def test_bad_channel_requests_are_explained(tmp_path):
    dem, outlet = valley()
    with pytest.raises(ValueError, match="channel.enabled"):
        run(tmp_path, dem, config(), [1.0], outlet=outlet)
    cfg = config(channel=ChannelConfig(True, threshold_km2=0.05))
    with pytest.raises(ValueError, match="not on the stream network"):
        run(tmp_path, dem, cfg, [1.0], outlet=outlet, gauges={"ridge": (0, 0)})


def test_config_rejects_misspelt_settings(tmp_path):
    f = tmp_path / "c.json"
    f.write_text('{"channel": {"enabled": true, "treshold_km2": 1}}')
    with pytest.raises(ValueError, match="treshold_km2"):
        load_spatial_config(f)


def test_outline_of_a_dem_already_cut_to_the_catchment():
    """The stream runs along the cut edge: water must not leave there."""
    r, c = np.mgrid[0:12, 0:10]
    dem = 10.0 + (11 - r) * 0.5 + c * 2.0           # stream in column 0
    dem[:, 0] -= 1.0
    whole = np.isfinite(dem)
    _, _, found = catchment.above_outlet(dem, (11, 0))
    assert found.sum() < 0.5 * whole.sum()
    outlet, gauges, found = catchment.above_outlet(dem, (10, 1), {"up": (5, 1)}, clipped=True)
    assert outlet == (11, 0) and found.all()
    assert gauges["up"][1] == 0
    padded = np.pad(dem, 3, constant_values=np.nan)
    outlet, _, found = catchment.above_outlet(padded, (14, 2), clipped=True)      # clicked just outside
    assert outlet == (14, 3) and found.sum() == whole.sum()
    with pytest.raises(ValueError, match="no elevation data"):
        catchment.above_outlet(padded, (0, 0), snap_cells=1)
