import numpy as np
import pandas as pd
import pytest

from evaluation import baseflow_index, kge, log_nse, nse, percent_bias
from pet import extraterrestrial_radiation_mj_day, hargreaves_hourly, penman_monteith_hourly
from terrain import accumulate, flow_network, upslope_mask


def test_extraterrestrial_radiation_matches_fao56_example_8():
    # FAO-56 Example 8: 20 deg S on 3 September gives 32.2 MJ m-2 day-1
    assert float(extraterrestrial_radiation_mj_day(246, -20.0)) == pytest.approx(32.2, abs=0.1)


def test_penman_monteith_matches_fao56_example_19():
    # FAO-56 Example 19 (N'Diaye, Senegal): 14:00-15:00 -> 0.63 mm/h, 02:00-03:00 -> 0.00
    to_w = 1e6 / 3600.0
    et = penman_monteith_hourly([38.0, 28.0], [52.0, 90.0], [3.3, 1.9],
                                [1.749 * to_w, -0.100 * to_w], elevation_m=8.0)
    assert et[0] == pytest.approx(0.63, abs=0.01)
    assert et[1] == pytest.approx(0.0, abs=0.01)


def test_hargreaves_daily_total_and_daylight():
    ts = pd.date_range("2026-07-15", periods=24, freq="h", tz="UTC")
    temp = 17.0 + 5.0 * np.cos(2 * np.pi * (np.arange(24) - 15) / 24)
    et = hargreaves_hourly(ts, temp, 51.5)
    ra = float(extraterrestrial_radiation_mj_day(196, 51.5))
    assert et.sum() == pytest.approx(0.0023 * 0.408 * ra * (17.0 + 17.8) * np.sqrt(10.0), rel=1e-6)
    assert et[0] == 0.0 and et[12] == et.max()


@pytest.mark.parametrize("lat", [67.0, 80.0, 90.0, -75.0])
@pytest.mark.parametrize("day", ["2026-06-21", "2026-12-21"])
def test_hargreaves_works_in_polar_day_and_night(lat, day):
    ts = pd.date_range(day, periods=24, freq="h", tz="UTC")
    et = hargreaves_hourly(ts, 10.0 + np.sin(np.arange(24)), lat)
    assert np.all(np.isfinite(et)) and np.all(et >= 0.0)


def test_scores():
    obs = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    assert nse(obs, obs) == kge(obs, obs) == log_nse(obs, obs) == pytest.approx(1.0)
    assert nse(obs, np.full(5, 2.5)) == pytest.approx(0.0)
    assert percent_bias(obs, obs * 1.1) == pytest.approx(10.0)
    assert baseflow_index(np.ones(50)) == pytest.approx(1.0)


def test_flow_network_drains_pits_and_conserves_area():
    dem = np.tile(100.0 - np.arange(10.0), (7, 1))
    dem[3, 4] -= 5.0  # pit
    down, order = flow_network(dem, outlets=[(3, 9)])
    assert order.size == dem.size
    acc = accumulate(down, order, np.ones(dem.shape))
    assert acc[3, 9] == dem.size
    assert upslope_mask(down, order, (3, 9), dem.shape).all()
    position = np.empty(dem.size, int)
    position[order] = np.arange(dem.size)
    linked = down >= 0
    assert np.all(position[linked] > position[down[linked]])
