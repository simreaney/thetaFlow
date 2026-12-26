"""Checks of the soil engine against exact solutions and an independent solver."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import richards
from simulate_soil_column import (
    SoilProperties, VEGETATION_LIBRARY, head_from_theta, hydraulic_conductivity, theta_from_head,
)

ROOT = Path(__file__).resolve().parents[1]
MM_H = 1.0 / 1000.0 / 3600.0
DAY = 86400.0
SOILS = {
    "sand": SoilProperties(0.045, 0.43, 14.5, 2.68, 8.25e-5),
    "loam": SoilProperties(0.078, 0.43, 3.6, 1.56, 2.89e-6),
    "clay_loam": SoilProperties(0.095, 0.41, 1.9, 1.31, 7.22e-7),
    "peat": SoilProperties(0.010, 0.80, 1.6, 1.25, 4.0e-6),
}
LOAM = SOILS["loam"]


@pytest.mark.parametrize("name", SOILS)
def test_kernel_curves_match_reference_functions(name):
    s = SOILS[name]
    h = -np.logspace(-1.9, 2, 30)  # drier than the straight-line section near saturation
    got = np.array([richards._hydraulics(v, s.theta_r, s.theta_s, s.alpha_per_m, s.n, s.ks_m_per_s,
                                         s.pore_connectivity, 1e-4) for v in h])
    np.testing.assert_allclose(got[:, 0], theta_from_head(h, s), rtol=1e-10)
    np.testing.assert_allclose(got[:, 2], hydraulic_conductivity(h, s), rtol=1e-4)
    # Slopes used by the Newton iteration, against central differences
    up, dn = (np.array([richards._hydraulics(v * f, s.theta_r, s.theta_s, s.alpha_per_m, s.n, s.ks_m_per_s,
                                             s.pore_connectivity, 1e-4) for v in h]) for f in (1 - 1e-6, 1 + 1e-6))
    width = -2e-6 * h
    np.testing.assert_allclose(got[:, 1], (up[:, 0] - dn[:, 0]) / width, rtol=1e-3)
    np.testing.assert_allclose(got[:, 3], (up[:, 2] - dn[:, 2]) / width, rtol=1e-2)


@pytest.mark.parametrize("name", SOILS)
def test_hydrostatic_equilibrium_above_and_below_water_table(name):
    """Exact solution: with no flow, h = depth - water table depth."""
    nz, dz, wt = 40, 0.05, 1.2
    z = richards.layer_centres(nz, dz)
    r = richards.advance(z - wt, SOILS[name], dz, 5 * DAY, lower_boundary="water_table",
                         lower_value=nz * dz - wt)
    np.testing.assert_allclose(r.head_m, z - wt, atol=1e-6)
    assert richards.water_table_depth(r.head_m, dz) == pytest.approx(wt, abs=1e-6)
    # ... and it is reached from a different start (dry sand conducts too slowly
    # to get there in a useful time)
    if name == "sand":
        return
    r = richards.advance(np.full(nz, -0.3), SOILS[name], dz, 3000 * DAY, lower_boundary="water_table",
                         lower_value=nz * dz - wt, max_substep_s=DAY)
    np.testing.assert_allclose(r.head_m, z - wt, atol=0.02)


@pytest.mark.parametrize("name, flux_mm_h", [("sand", 5.0), ("loam", 2.0), ("clay_loam", 0.5)])
def test_steady_infiltration_to_water_table(name, flux_mm_h):
    """Exact steady state: dh/dz = 1 - q/K(h), integrated up from the water table."""
    s, q, wt, dz = SOILS[name], flux_mm_h * MM_H, 1.5, 0.01
    nz = 150
    r = richards.advance(np.full(nz, -0.5), s, dz, 400 * DAY, rain_m_per_s=q, lower_boundary="water_table",
                         lower_value=0.0, max_substep_s=DAY)
    k = lambda h: float(hydraulic_conductivity(np.array([h[0]]), s)[0])
    ode = solve_ivp(lambda y, h: [-(1.0 - q / k(h))], (0.0, wt), [0.0], rtol=1e-9, atol=1e-11,
                    dense_output=True, max_step=0.01)
    exact = ode.sol(wt - richards.layer_centres(nz, dz))[0]
    np.testing.assert_allclose(r.head_m, exact, atol=0.01)
    r = richards.advance(r.head_m, s, dz, DAY, rain_m_per_s=q, lower_boundary="water_table", lower_value=0.0)
    assert r.drainage_m / DAY == pytest.approx(q, rel=1e-3)


def test_transient_infiltration_matches_independent_solver():
    """Rain into dry layered soil, against a method-of-lines solution (scipy BDF)."""
    nz, dz, hours, rain = 100, 0.01, 6.0, 8.0 * MM_H
    upper = np.arange(nz) < 30
    s = SoilProperties(*(np.where(upper, a, b) for a, b in zip(
        (0.065, 0.41, 7.5, 1.89, 1.23e-5, 0.5), (0.078, 0.43, 3.6, 1.56, 2.89e-6, 0.5))))
    h0 = np.full(nz, -2.0)
    r = richards.advance(h0, s, dz, hours * 3600, rain_m_per_s=rain, dtheta_target=0.001, max_substep_s=30.0)

    def rhs(_t, h):
        k = hydraulic_conductivity(h, s)
        q = np.empty(nz + 1)
        q[0], q[-1] = rain, k[-1]
        q[1:-1] = 0.5 * (k[1:] + k[:-1]) * ((h[:-1] - h[1:]) / dz + 1.0)
        eps = 1e-6
        cap = (theta_from_head(h + eps, s) - theta_from_head(h - eps, s)) / (2 * eps)
        return (q[:-1] - q[1:]) / dz / cap

    ref = solve_ivp(rhs, (0, hours * 3600), h0, method="BDF", rtol=1e-6, atol=1e-7,
                    uband=1, lband=1).y[:, -1]
    np.testing.assert_allclose(theta_from_head(r.head_m, s), theta_from_head(ref, s), atol=2e-3)


def test_ponded_infiltration_tends_to_ks():
    r = np.full(60, -1.0)
    for _ in range(5):
        step = richards.advance(r, LOAM, 0.02, 12 * 3600, rain_m_per_s=30 * MM_H)
        r = step.head_m
    assert step.infiltration_m / (12 * 3600) == pytest.approx(LOAM.ks_m_per_s, rel=0.03)


def test_sealed_column_fills_from_below_then_ponds():
    nz, dz = 20, 0.05
    head = np.full(nz, -1.0)
    depths, runoff = [], []
    before = richards.storage_m(head, LOAM, dz)
    total_in = 0.0
    for _ in range(80):
        step = richards.advance(head, LOAM, dz, 3600.0, rain_m_per_s=3 * MM_H, lower_boundary="no_flow")
        head = step.head_m
        total_in += step.infiltration_m
        depths.append(richards.water_table_depth(head, dz))
        runoff.append(step.runoff_m)
    wt = np.array(depths)
    risen = wt[np.isfinite(wt)]
    assert np.all(np.diff(risen) <= 1e-6) and risen[-1] == pytest.approx(0.0, abs=0.01)
    assert runoff[0] == 0.0 and runoff[-1] == pytest.approx(3 * MM_H * 3600, rel=1e-3)
    assert richards.storage_m(head, LOAM, dz) - before == pytest.approx(total_in, abs=1e-6)


def test_perched_water_fills_layer_by_layer():
    """Regression: water above a tight layer used to jump straight to runoff
    while the topsoil was still unsaturated."""
    nz, dz = 40, 0.025
    ks = np.where(np.arange(nz) < 20, 1.5e-5, 1e-8)
    s = SoilProperties(0.065, 0.41, 3.6, 1.56, ks)
    head = np.full(nz, -1.0)
    for _ in range(24):
        step = richards.advance(head, s, dz, 3600.0, rain_m_per_s=8 * MM_H)
        head = step.head_m
        if step.runoff_m > 1e-9:
            assert head[0] > -0.03
            break
    else:
        pytest.fail("the perched layer never reached the surface")
    assert np.all(head[:20] > -0.03) and head[19] > 0.3  # perched table, near-hydrostatic


def test_seepage_when_lateral_inflow_exceeds_capacity():
    nz, dz = 20, 0.05
    lateral = np.zeros(nz)
    lateral[-1] = 5 * MM_H
    head = np.linspace(-0.9, 0.05, nz)
    for _ in range(100):
        step = richards.advance(head, LOAM, dz, 3600.0, lateral_in_m_per_s=lateral, lower_boundary="no_flow")
        head = step.head_m
    assert step.runoff_m == pytest.approx(5 * MM_H * 3600, rel=1e-3)
    assert step.infiltration_m < 0.0


@pytest.mark.parametrize("name", SOILS)
@pytest.mark.parametrize("base", list(richards.LOWER_BOUNDARIES))
def test_water_balance_under_storms_and_drying(name, base):
    nz, dz = 30, 0.05
    s = SOILS[name]
    head = np.full(nz, -1.0)
    roots = richards.root_fractions(nz, dz, 0.6)
    value = {"water_table": 0.3, "limited_drainage": 1e-8}.get(base, 0.0)
    start, net = richards.storage_m(head, s, dz), 0.0
    for hour in range(240):
        step = richards.advance(
            head, s, dz, 3600.0, rain_m_per_s=25 * MM_H if hour % 60 < 3 else 0.0,
            soil_evaporation_demand_m_per_s=0.05 * MM_H, transpiration_demand_m_per_s=0.2 * MM_H,
            root_share=roots, slope_factor_per_m=0.002, lower_boundary=base, lower_value=value)
        head = step.head_m
        net += (step.rain_m - step.runoff_m - step.soil_evaporation_m - step.transpiration_m
                - step.drainage_m - step.lateral_out_m)
    assert np.all(np.isfinite(head))
    assert richards.storage_m(head, s, dz) - start == pytest.approx(net, abs=5e-6)


def test_root_uptake_declines_with_drought_and_stops_at_wilting():
    grass = VEGETATION_LIBRARY["grass"]
    nz, dz = 20, 0.05
    head = np.full(nz, -1.0)
    roots = richards.root_fractions(nz, dz, grass.rooting_depth_m)
    daily = []
    for _ in range(80):
        step = richards.advance(head, LOAM, dz, DAY, transpiration_demand_m_per_s=0.2 * MM_H,
                                root_share=roots, stress_heads_m=grass.stress_heads_m, lower_boundary="no_flow")
        head = step.head_m
        daily.append(step.transpiration_m * 1000)
    daily = np.array(daily)
    assert daily[0] == pytest.approx(4.8, rel=0.01)
    partial = (daily > 0.05 * 4.8) & (daily < 0.95 * 4.8)
    assert partial.sum() >= 5                      # gradual, not a sudden stop
    assert daily[-1] < 0.2 * 4.8
    assert head.min() > -100.0                     # roots do not dry soil past wilting


def test_evaporation_is_limited_by_dry_soil():
    head = np.full(40, -1.0)
    first = richards.advance(head, LOAM, 0.01, 6 * 3600.0, soil_evaporation_demand_m_per_s=0.2 * MM_H,
                             lower_boundary="no_flow")
    assert first.soil_evaporation_m * 1000 == pytest.approx(1.2, rel=1e-6)  # wet soil meets demand
    days = []
    for _ in range(30):
        step = richards.advance(head, LOAM, 0.01, DAY, soil_evaporation_demand_m_per_s=0.2 * MM_H,
                                lower_boundary="no_flow")
        head = step.head_m
        days.append(step.soil_evaporation_m * 1000)
    assert np.all(np.diff(days) < 1e-9) and days[-1] < 1.0
    assert head.min() >= richards.H_AIR_DRY - 1e-6


def test_root_fractions():
    f = richards.root_fractions(20, 0.05, 0.3)
    assert f.sum() == pytest.approx(1.0) and np.all(np.diff(f[:6]) < 0) and np.all(f[6:] == 0)
    assert richards.root_fractions(10, 0.05, 2.0).sum() == pytest.approx(1.0)
    assert not richards.root_fractions(10, 0.05, 0.0).any()


def test_runs_without_numba_and_gives_the_same_answer():
    code = (
        "import sys; sys.modules['numba'] = None\n"
        "import numpy as np, richards\n"
        "from simulate_soil_column import SoilProperties\n"
        "assert not richards.NUMBA_AVAILABLE\n"
        "s = SoilProperties(0.078, 0.43, 3.6, 1.56, 2.89e-6)\n"
        "r = richards.advance(np.full(10, -1.0), s, 0.1, 3600.0, rain_m_per_s=20/3.6e6)\n"
        "print(','.join(repr(float(v)) for v in r.head_m))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    plain = np.array([float(v) for v in out.stdout.strip().split(",")])
    fast = richards.advance(np.full(10, -1.0), LOAM, 0.1, 3600.0, rain_m_per_s=20 * MM_H).head_m
    np.testing.assert_allclose(plain, fast, rtol=1e-9)


def test_head_from_theta_round_trip():
    h = np.array([-0.1, -1.0, -10.0])
    np.testing.assert_allclose(head_from_theta(theta_from_head(h, LOAM), LOAM), h, rtol=1e-6)
