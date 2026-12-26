"""Potential evapotranspiration (PET) estimates for thetaFlow.

* :func:`penman_monteith_hourly` – FAO-56 Penman–Monteith from weather-station
  data (radiation, temperature, humidity, wind).  Preferred when available.
* :func:`hargreaves_hourly` – FAO-56 Hargreaves–Samani from temperature only,
  spread over daylight hours.  Fallback when nothing else is available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd



def _solar_geometry(day_of_year, lat_rad):
    """Inverse relative Earth–Sun distance, declination and sunset hour angle.

    The sunset angle is clipped so polar day (pi) and polar night (0) are valid.
    """
    doy = np.asarray(day_of_year, float)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    omega_s = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(decl), -1.0, 1.0))
    return dr, decl, omega_s


def extraterrestrial_radiation_mj_day(day_of_year, lat_deg: float):
    """Daily extraterrestrial radiation Ra (MJ m-2 day-1), FAO-56 eq. 21."""
    phi = np.radians(np.clip(lat_deg, -89.9, 89.9))
    dr, decl, ws = _solar_geometry(day_of_year, phi)
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws)
    )
    return np.maximum(ra, 0.0)


def _sin_solar_elevation(ts: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> np.ndarray:
    phi = np.radians(np.clip(lat_deg, -89.9, 89.9))
    _, decl, _ = _solar_geometry(ts.day_of_year.to_numpy(), phi)
    solar_hour = (ts.hour + ts.minute / 60.0).to_numpy() + 0.5 + lon_deg / 15.0
    hour_angle = np.pi / 12.0 * (solar_hour - 12.0)
    return np.maximum(
        np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle), 0.0
    )


def hargreaves_hourly(timestamps, temp_c, lat_deg: float, lon_deg: float = 0.0) -> np.ndarray:
    """Hargreaves–Samani PET (mm/h) for hourly UTC timestamps.

    ET0 = 0.0023 · 0.408 · Ra · (Tmean + 17.8) · sqrt(Tmax − Tmin) per day
    (FAO-56 eq. 52), shared between hours in proportion to the sine of the
    solar elevation, so PET is zero at night.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    temp = pd.Series(np.asarray(temp_c, float), index=ts)
    day = ts.floor("D")
    grouped = temp.groupby(day)
    tmean = grouped.transform("mean").to_numpy()
    trange = (grouped.transform("max") - grouped.transform("min")).to_numpy()
    # Part days (start / end of a record) do not show the full daily range
    full = grouped.transform("size").to_numpy() >= 20
    if full.any():
        trange = np.where(full, trange, np.median(trange[full]))
    ra = extraterrestrial_radiation_mj_day(ts.day_of_year.to_numpy(), lat_deg)
    et0_day = np.maximum(0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(np.maximum(trange, 0.0)), 0.0)

    # Hour weights are normalised over the full day, not only the hours supplied
    days = day.unique()
    all_hours = days.repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(days)), unit="h")
    totals = pd.Series(_sin_solar_elevation(all_hours, lat_deg, lon_deg)).groupby(
        all_hours.floor("D")).sum()
    total = totals.reindex(day).to_numpy()
    weight = np.divide(_sin_solar_elevation(ts, lat_deg, lon_deg), total,
                       out=np.zeros(len(ts)), where=total > 1e-9)
    return et0_day * weight


def penman_monteith_hourly(
    temp_c,
    rh_percent,
    wind_m_s,
    net_radiation_w_m2,
    elevation_m: float = 0.0,
    wind_height_m: float = 2.0,
) -> np.ndarray:
    """FAO-56 hourly Penman–Monteith reference ET (mm/h) for short grass.

    Uses measured *net* radiation (positive downward).  Soil heat flux is 0.1 Rn
    by day and 0.5 Rn at night (FAO-56 eqs 45–46).  Negative values (dew) are
    set to zero.
    """
    t = np.asarray(temp_c, float)
    rh = np.clip(np.asarray(rh_percent, float), 0.0, 100.0)
    u2 = np.maximum(np.asarray(wind_m_s, float), 0.0) * 4.87 / np.log(67.8 * wind_height_m - 5.42)
    rn = np.asarray(net_radiation_w_m2, float) * 3600.0 / 1.0e6  # MJ m-2 h-1
    g = np.where(rn > 0.0, 0.1, 0.5) * rn
    pressure = 101.3 * ((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26
    gamma = 0.665e-3 * pressure
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    delta = 4098.0 * es / (t + 237.3) ** 2
    et0 = (0.408 * delta * (rn - g) + gamma * 37.0 / (t + 273.0) * u2 * es * (1.0 - rh / 100.0)) / (
        delta + gamma * (1.0 + 0.34 * u2)
    )
    return np.maximum(et0, 0.0)
