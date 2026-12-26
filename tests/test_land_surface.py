"""Leaf interception and sealed ground, on their own and inside both models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import richards
from land_surface import LandSurface, bucket_step
from simulate_soil_column import (
    VEGETATION_LIBRARY,
    ColumnConfig,
    SimulationConfig,
    SoilProperties,
    VegetationType,
    run_simulation,
)
from simulate_spatial import SpatialConfig, run_spatial_simulation
from spatial_utils import load_code_map, load_vegetation_types

ROOT = Path(__file__).resolve().parents[1]
VEG_JSON = ROOT / "vegetation_types.json"
MM_H = 1.0 / 3.6e6
LOAM = SoilProperties(theta_r=0.078, theta_s=0.43, alpha_per_m=3.6, n=1.56, ks_m_per_s=2.89e-6)
TREES = VegetationType("trees", 1.0, interception_capacity_mm=1.2, wet_canopy_evaporation_mm_h=0.15)
LEAVES = VegetationType("leaves", 0.3, interception_capacity_mm=1.0)
TOWN = VegetationType("town", 0.3, interception_capacity_mm=1.0, sealed_fraction=0.6)


def land(*veg, sealed_fraction=None, **settings):
    return LandSurface(list(veg), SimulationConfig(**settings), sealed_fraction)


def one(surface, rain, pet, hours=1.0):
    return surface.step([rain * MM_H], [pet * MM_H], hours * 3600.0)


# --- The bucket --------------------------------------------------------------

def test_bucket_matches_fine_time_stepping():
    rng = np.random.default_rng(4)
    for _ in range(30):
        cap, store = rng.uniform(0.1, 3.0), 0.0
        fine = store
        total, fine_total = np.zeros(2), np.zeros(2)
        for _ in range(10):
            rain, evap = rng.choice([0.0, 0.3, 4.0]), rng.uniform(0.01, 1.0)
            store, e, o, wet = bucket_step(np.array(store), np.array(cap), np.array(rain), np.array(evap), 1.0)
            total += [float(e), float(o)]
            assert 0.0 <= wet <= 1.0
            for _ in range(2000):
                fine += rain / 2000
                out = min(fine, evap / 2000)
                spill = max(fine - out - cap, 0.0)
                fine += -out - spill
                fine_total += [out, spill]
        assert float(store) == pytest.approx(fine, abs=2e-3)
        np.testing.assert_allclose(total, fine_total, atol=2e-2)


def test_interception_does_not_depend_on_the_step_length():
    whole, parts = land(TREES), land(TREES)
    a = one(whole, 2.0, 0.1, hours=6.0)
    b = [one(parts, 2.0, 0.1, hours=0.5) for _ in range(12)]
    assert a.interception_evaporation_m[0] == pytest.approx(sum(s.interception_evaporation_m[0] for s in b))
    assert a.ground_rain_m[0] == pytest.approx(sum(s.ground_rain_m[0] for s in b))


# --- Leaves ------------------------------------------------------------------

def test_small_shower_never_reaches_the_ground():
    s = land(LEAVES)
    step = one(s, 0.8, 0.0)
    assert step.ground_rain_m[0] == 0.0
    assert s.canopy_store[0] == pytest.approx(0.0008)
    assert one(s, 0.8, 0.0).ground_rain_m[0] == pytest.approx(0.0006)     # 1.6 mm fell, leaves hold 1.0


def test_wet_leaves_do_not_transpire():
    s = land(LEAVES)
    wet = one(s, 5.0, 0.2)                    # leaves stay wet all hour
    assert wet.interception_evaporation_m[0] == pytest.approx(0.2e-3)
    assert wet.open_demand[0] * wet.plant_factor[0] == 0.0
    s.canopy_store[:] = 0.05e-3               # enough for a quarter of the hour
    drying = one(s, 0.0, 0.2)
    assert drying.open_demand[0] * drying.plant_factor[0] == pytest.approx(0.75 * 0.2 * MM_H)


def test_trees_dry_at_night_but_grass_does_not():
    trees, grass = land(TREES), land(LEAVES)
    for s in (trees, grass):
        one(s, 5.0, 0.0)
    assert one(trees, 0.0, 0.0).interception_evaporation_m[0] == pytest.approx(0.15e-3)
    assert one(grass, 0.0, 0.0).interception_evaporation_m[0] == 0.0


def test_total_evaporation_never_exceeds_pet_for_short_vegetation():
    rng = np.random.default_rng(1)
    s = land(LEAVES, TOWN, VegetationType("half", 0.3, canopy_cover=0.5, interception_capacity_mm=1.0), None)
    for _ in range(200):
        pet = rng.uniform(0, 0.6) * MM_H
        step = s.step(np.full(4, rng.choice([0, 0, 0.3, 5.0]) * MM_H), np.full(4, pet), 3600.0)
        used = step.interception_evaporation_m + step.sealed_evaporation_m
        # No standing water: all that is left goes to soil and plants
        left = step.open_demand * (step.soil_factor + step.plant_factor) * 3600.0
        assert np.all(used + left <= pet * 3600.0 + 1e-15)
        standing = step.open_demand * 3600.0
        assert np.all(used + standing <= pet * 3600.0 + 1e-15)


def test_switches_and_limits():
    off = land(TREES, TOWN, interception=False, sealed_surfaces=False)
    step = off.step(np.full(2, 5 * MM_H), np.full(2, 0.2 * MM_H), 3600.0)
    np.testing.assert_allclose(step.ground_rain_m, 0.005)
    np.testing.assert_allclose(step.open_demand, 0.2 * MM_H)
    for bad in ({"sealed_storage_mm": -1.0}, {"storm_drain_share": 1.5}):
        with pytest.raises(ValueError):
            land(TOWN, **bad)
    with pytest.raises(ValueError, match="between 0 and 1"):
        land(TOWN, sealed_fraction=[60.0])     # percent given by mistake


def test_annual_interception_is_in_the_published_uk_range():
    """Forest Research: conifers lose 25-45 % of annual rain, broadleaves 10-25 %."""
    rng = np.random.default_rng(0)             # 1500 mm/yr falling in 19 % of hours, as at Dacre
    hours = 24 * 365
    storm = np.repeat(rng.random(hours // 6) < 0.19, 6)
    rain = np.where(storm, rng.exponential(0.9, hours), 0.0)
    pet = np.maximum(0.0, 0.16 * np.sin(np.arange(hours) / 24 * 2 * np.pi)) * 0.8
    names = ["coniferous_woodland", "broadleaf_woodland", "grass"]
    s = land(*[VEGETATION_LIBRARY[n] for n in names])
    lost = sum(s.step(np.full(3, r * MM_H), np.full(3, e * MM_H), 3600.0).interception_evaporation_m
               for r, e in zip(rain, pet)) / (rain.sum() / 1000.0)
    assert 0.25 < lost[0] < 0.45 and 0.10 < lost[1] < 0.25 and lost[2] < lost[1]


# --- Sealed ground -----------------------------------------------------------

def test_sealed_share_sheds_rain_and_fills_drains():
    s = land(TOWN, sealed_storage_mm=0.5, storm_drain_share=0.25)
    step = one(s, 10.0, 0.0)
    shed = 0.6 * 9.5e-3
    assert step.sealed_runoff_m[0] == pytest.approx(0.75 * shed)
    assert step.storm_drain_m[0] == pytest.approx(0.25 * shed)
    assert step.ground_rain_m[0] == pytest.approx(0.4 * 9.0e-3)
    assert s.storage_m()[0] == pytest.approx(0.6 * 0.5e-3 + 0.4 * 1.0e-3)


def test_raster_values_replace_vegetation_values_except_gaps():
    s = land(TOWN, TOWN, LEAVES, sealed_fraction=[[0.1, np.nan, 1.0]])
    np.testing.assert_allclose(s.sealed, [0.1, 0.6, 1.0])


@pytest.mark.parametrize("open_share", [0.0, 0.25, 1.0])
def test_infiltration_capacity_scales_with_the_open_share(open_share):
    """A flooded, nearly saturated soil takes in Ks times the open share."""
    out = richards.advance(np.full(20, -0.001), LOAM, 0.05, 6 * 3600.0, rain_m_per_s=20 * MM_H,
                           open_share=open_share)
    if open_share == 1.0:
        assert out.infiltration_m == pytest.approx(LOAM.ks_m_per_s * 6 * 3600, rel=0.02)
    assert out.runoff_m + out.infiltration_m == pytest.approx(out.rain_m, abs=1e-9)
    assert out.infiltration_m <= 1.02 * max(open_share, 1e-15) * (1.0 / 0.05 * 2 + 1) * LOAM.ks_m_per_s * 6 * 3600
    if open_share == 0.0:
        assert out.infiltration_m == pytest.approx(0.0, abs=1e-12)


def forcing(rain, pet=0.1):
    return pd.DataFrame({"rainfall_mm_h": rain, "pet_mm_h": pet, "dt_seconds": 3600.0})


def test_column_balance_and_urban_runoff():
    rain = np.tile([0.0, 6.0, 2.0, 0.0, 0.0, 0.0], 8)
    runoff = {}
    for name in ("grass", "suburban", "urban", "coniferous_woodland"):
        _, d = run_simulation(LOAM, ColumnConfig(20, 0.05), SimulationConfig(), forcing(rain),
                              vegetation=VEGETATION_LIBRARY[name])
        assert d["balance_error_mm"].abs().max() < 1e-5
        runoff[name] = d["runoff_mm_h"].sum()
    # Whatever falls on roofs and roads, less a few thin films of water, runs off
    assert runoff["grass"] == pytest.approx(0.0, abs=1e-9)
    assert 0.8 * 0.85 * rain.sum() < runoff["urban"] < 0.8 * rain.sum()
    assert runoff["suburban"] == pytest.approx(runoff["urban"] * 5 / 8)


def spatial(tmp_path, veg, rain, channel=False, **kw):
    r, c = np.mgrid[0:10, 0:9]
    dem = 50.0 + np.abs(c - 4) * 1.0 + (9 - r) * 0.5
    cfg = SpatialConfig(cell_size_m=20.0, column=ColumnConfig(10, 0.1), save_npy_arrays=False)
    cfg.channel.enabled, cfg.channel.threshold_km2 = channel, 0.004
    for k, v in kw.pop("sim", {}).items():
        setattr(cfg.simulation, k, v)
    return run_spatial_simulation(
        dem=dem, landcover_codes=None, soil_codes=None, veg_json_path=VEG_JSON, soil_types_json_path=None,
        code_to_veg_name={}, forcing_uniform=forcing(rain), forcing_gridded=None, cfg=cfg, output_dir=tmp_path,
        default_vegetation=veg, render_animations=False, verbose=False, **kw)


@pytest.mark.parametrize("channel", [False, True])
@pytest.mark.parametrize("drains", [0.0, 0.7])
def test_spatial_balance_with_drains(tmp_path, channel, drains):
    kw = {"outlet": (9, 4)} if channel else {}
    res = spatial(tmp_path, "urban", [0, 8, 3, 0, 0, 0, 5, 0], channel, sim={"storm_drain_share": drains}, **kw)
    d = res["diagnostics"]
    np.testing.assert_allclose(d["balance_error_mm"], 0.0, atol=1e-5)
    assert d["storm_drain_mm"].sum() == pytest.approx(drains * d["sealed_runoff_mm"].sum())
    # Drains empty into the stream when there is one; otherwise they leave the model
    lost = 0.0 if channel else d["storm_drain_mm"].sum()
    assert d["storm_drain_outflow_mm"].sum() == pytest.approx(lost)
    assert d["interception_mm"].sum() > 0.0


def test_roof_water_can_soak_in_further_downhill(tmp_path):
    sealed = np.zeros((10, 9))
    sealed[:3] = 1.0                           # a car park above a lawn
    res = spatial(tmp_path, "grass", [6.0] + [0.0] * 5, sealed_fraction_grid=sealed)
    np.testing.assert_allclose(res["cumulative_sealed_runoff_mm"][:3], 5.4, atol=0.11)
    assert np.all(res["cumulative_sealed_runoff_mm"][3:] == 0.0)
    assert res["cumulative_runon_infiltration_mm"][3:6].sum() > 1.0
    assert np.all(res["cumulative_runon_infiltration_mm"][:3] < 1e-9)


# --- Definitions -------------------------------------------------------------

def test_library_and_json_agree():
    lib = load_vegetation_types(VEG_JSON)
    for name, veg in VEGETATION_LIBRARY.items():
        for key in ("rooting_depth_m", "pet_scale", "interception_capacity_mm",
                    "wet_canopy_evaporation_mm_h", "sealed_fraction"):
            assert getattr(lib[name], key) == getattr(veg, key), (name, key)


def test_every_preset_names_a_known_type():
    known = {e["name"] for e in json.loads(VEG_JSON.read_text(encoding="utf-8"))["vegetation_types"]}
    for preset in (ROOT / "landcover_maps").glob("*.json"):
        assert set(load_code_map(preset).values()) <= known, preset.name
