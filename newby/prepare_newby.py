#!/usr/bin/env python3
"""Download and clean the Newby Beck (River Eden DTC) test data.

    python newby/prepare_newby.py                 # 100 m grid
    python newby/prepare_newby.py --cell-size 50
    python newby/prepare_newby.py --rainfall-csv my_newby_gauge.csv

Writes to ``newby/data/`` (not tracked by git):

* ``forcing_hourly.csv``   rainfall and Penman-Monteith PET, ready for thetaFlow
* ``flow_hourly.csv``      observed flow (m3/s) at the outlet and sub-catchments
* ``grid_<res>m.npz``      DEM, catchment mask, drainage network inputs, land cover
* ``dem_<res>m.tif``       the DEM as a GeoTIFF, NoData outside the catchment
* ``landcover_<res>m.tif`` ESA WorldCover codes (use landcover_maps/esa_worldcover.json)

Data sources
------------
* Flow and weather: Haygarth, P., Reaney, S.M., Quinn, P. et al., "River Eden
  Demonstration Test Catchment river flow and nutrient time series monitoring
  dataset", Zenodo, https://doi.org/10.5281/zenodo.15828175 (CC BY 4.0).
* Elevation: Copernicus DEM GLO-30 (ESA / Airbus), from the AWS open data copy.
* Land cover: ESA WorldCover 2021 v200 (CC BY 4.0), from the AWS open data copy.

The Zenodo record has no rain gauge at Newby.  Dacre Beck's weather station,
about 18 km to the west, is used unless ``--rainfall-csv`` is given.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pet import penman_monteith_hourly  # noqa: E402
from terrain import accumulate, flow_network, upslope_mask  # noqa: E402

RECORD = "https://zenodo.org/api/records/15828175/files"
FLOW_FILES = {"outlet": "Newby_out_flow.csv", "sub_mitigation": "Newby_subm_flow.csv",
              "sub_control": "Newby_subc_flow.csv"}
AWS_FILES = {"dacre": ("Dacre_AWS.csv", 3), "pow": ("Pow_AWS.csv", 2)}
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N54_00_W003_00_DEM/"
           "Copernicus_DSM_COG_10_N54_00_W003_00_DEM.tif")
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_N54W003_Map.tif")

# Longitude/latitude boxes published with the record ("geog extent" files).
# The third box has no sub-catchment letter in its file name; it is taken to be
# the control sub-catchment because the outlet and mitigation boxes are named.
GAUGE_BOXES = {
    "outlet": (-2.626693, -2.617037, 54.582523, 54.586826),
    "sub_mitigation": (-2.649562, -2.648199, 54.569490, 54.570523),
    "sub_control": (-2.626747, -2.623121, 54.565443, 54.567707),
}
FAULT_CODE = 7999.0
BOUNDS_BNG = (354000.0, 513000.0, 366600.0, 524700.0)  # EPSG:27700, divisible by 25/50/100/150/300
STATION_ELEVATION_M = 200.0  # affects PET by under 1 % per 100 m


def download(name: str, folder: Path) -> Path:
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}")
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(f"{RECORD}/{name}/content", part)
        part.rename(path)
    return path


def read_series(path: Path, header_rows: int) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=header_rows, header=None)
    index = pd.to_datetime(df[0].astype(str) + " " + df[1].astype(str), errors="coerce")
    df = df.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").set_index(index)
    df = df[df.index.notna()]
    return df[~df.index.duplicated()].sort_index()


def load_flow(folder: Path) -> pd.DataFrame:
    """Hourly mean flow (m3/s).  Runs of one repeated value longer than a day
    are sensor faults and become gaps."""
    out = {}
    for gauge, name in FLOW_FILES.items():
        q = read_series(download(name, folder), 3).iloc[:, 0].asfreq("15min")
        run = (q.diff() != 0).cumsum()
        stuck = q.groupby(run).transform("size") > 96
        if stuck.any():
            print(f"  {gauge}: removed {stuck.sum() / 96:.0f} days with the flow stuck on one value")
        out[gauge] = q.mask(stuck).resample("1h").mean()
    return pd.DataFrame(out)


def load_weather(folder: Path) -> dict[str, pd.DataFrame]:
    names = ["wind_dir", "wind_max", "wind_min", "wind", "temp", "rh", "net_rad", "battery", "rain"]
    out = {}
    for site, (name, header) in AWS_FILES.items():
        df = read_series(download(name, folder), header).iloc[:, :9]
        df.columns = names
        faults = int((df == FAULT_CODE).sum().sum())
        df = df.mask(df >= FAULT_CODE)
        print(f"  {site}: removed {faults} values equal to the fault code {FAULT_CODE:.0f}")
        rain = df["rain"].resample("15min").sum(min_count=1).resample("1h").sum(min_count=4)
        hourly = df[["wind", "temp", "rh", "net_rad"]].resample("1h").mean()
        out[site] = hourly.assign(rain=rain)
    return out


def build_forcing(weather: dict[str, pd.DataFrame], rainfall_csv: Path | None) -> pd.DataFrame:
    main, backup = weather["dacre"], weather["pow"].reindex(weather["dacre"].index)
    met = main.drop(columns="rain").interpolate(limit=3)
    met = met.fillna(backup.drop(columns="rain"))
    hour = met.index.hour
    for col in met:  # remaining gaps: typical value for that month and hour
        met[col] = met[col].fillna(met.groupby([met.index.month, hour])[col].transform("mean"))
    pet = penman_monteith_hourly(met["temp"], met["rh"], met["wind"], met["net_rad"],
                                 elevation_m=STATION_ELEVATION_M)

    if rainfall_csv is not None:
        user = pd.read_csv(rainfall_csv, parse_dates=["timestamp"]).set_index("timestamp")["rainfall_mm"]
        if user.index.tz is not None:
            user.index = user.index.tz_convert("UTC").tz_localize(None)
        rain = user.mask(user >= FAULT_CODE).resample("1h").sum(min_count=1).reindex(met.index)
        source = pd.Series("user", index=met.index)
        fallbacks = [("dacre", main["rain"]), ("pow", backup["rain"])]
    else:
        rain, source = main["rain"].copy(), pd.Series("dacre", index=met.index)
        fallbacks = [("pow", backup["rain"])]
    for name, other in fallbacks:
        use = rain.isna() & other.notna()
        rain, source = rain.where(~use, other), source.mask(use, name)
    source = source.mask(rain.isna(), "none (set to 0)")
    print("  rainfall hours by source:", source.value_counts().to_dict())
    return pd.DataFrame({
        "timestamp": met.index, "rainfall_mm_h": rain.fillna(0.0).to_numpy(),
        "pet_mm_h": np.round(pet, 5), "rainfall_source": source.to_numpy(),
    })


def _warp(url: str, cell: float, resampling, dtype=float) -> tuple[np.ndarray, object]:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    x0, y0, x1, y1 = BOUNDS_BNG
    shape = (int(round((y1 - y0) / cell)), int(round((x1 - x0) / cell)))
    transform = from_origin(x0, y1, cell, cell)
    data = np.zeros(shape, dtype=dtype)
    with rasterio.open(url) as src:
        reproject(rasterio.band(src, 1), data, dst_transform=transform, dst_crs="EPSG:27700",
                  resampling=resampling)
    return data, transform


def _box_cells(box, transform, shape):
    from rasterio.warp import transform as warp_points

    lon0, lon1, lat0, lat1 = box
    xs, ys = warp_points("EPSG:4326", "EPSG:27700", [lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    cell = transform.a
    c0, c1 = int((min(xs) - transform.c) / cell) - 2, int((max(xs) - transform.c) / cell) + 3
    r0, r1 = int((transform.f - max(ys)) / cell) - 2, int((transform.f - min(ys)) / cell) + 3
    mask = np.zeros(shape, bool)
    mask[max(r0, 0):r1, max(c0, 0):c1] = True
    return mask


def _largest_in(mask: np.ndarray, values: np.ndarray) -> tuple[int, int]:
    masked = np.where(mask, values, -np.inf)
    return tuple(int(v) for v in np.unravel_index(np.argmax(masked), masked.shape))


def build_grid(cell: int, folder: Path) -> dict:
    """Outline the catchment on a 25 m grid, then aggregate to the model grid."""
    import rasterio
    from rasterio.enums import Resampling

    fine = 25
    if cell % fine or any((b - a) % cell for a, b in ((BOUNDS_BNG[0], BOUNDS_BNG[2]), (BOUNDS_BNG[1], BOUNDS_BNG[3]))):
        raise SystemExit("--cell-size must be 25, 50, 75, 100, 150, 225 or 300 m")
    k = cell // fine
    print("Outlining the catchment from the Copernicus DEM")
    z, transform = _warp(DEM_URL, fine, Resampling.bilinear)
    down, order = flow_network(z)
    area = accumulate(down, order, np.full(z.shape, fine * fine / 1.0e6))
    fine_cells = {g: _largest_in(_box_cells(b, transform, z.shape), area) for g, b in GAUGE_BOXES.items()}
    masks = {g: upslope_mask(down, order, rc, z.shape) for g, rc in fine_cells.items()}
    catchment = masks["outlet"]

    def blocks(a):
        nr, nc = a.shape[0] // k, a.shape[1] // k
        return a[:nr * k, :nc * k].reshape(nr, k, nc, k).swapaxes(1, 2).reshape(nr, nc, k * k)

    share = blocks(catchment.astype(float)).mean(axis=2)
    mask = share >= 0.5
    or_, oc_ = fine_cells["outlet"]
    outlet = (or_ // k, oc_ // k)
    mask[outlet] = True
    dem = blocks(z).mean(axis=2)
    # Drainage directions on the coarse grid follow the valley floor, so use the
    # lowest elevation along the main channels ("burned" DEM)
    stream = catchment & (area >= 0.1)
    valley = blocks(np.where(stream, z, np.inf)).min(axis=2)
    drainage_dem = np.where(np.isfinite(valley), valley, dem)
    cdown, corder = flow_network(drainage_dem, active_mask=mask, outlets=[outlet])
    reached = np.zeros(mask.size, bool)
    reached[corder] = True
    mask &= reached.reshape(mask.shape)
    carea = accumulate(cdown, corder, np.where(mask, cell * cell / 1.0e6, 0.0))

    gauges = {"outlet": outlet}
    for g in ("sub_mitigation", "sub_control"):
        r, c = fine_cells[g][0] // k, fine_cells[g][1] // k
        near = np.zeros(mask.shape, bool)
        near[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = True
        target = masks[g].sum() * fine * fine / 1.0e6
        gauges[g] = _largest_in(near & mask, -np.abs(np.log(np.maximum(carea, 1e-9) / target)))
    for g, rc in gauges.items():
        print(f"  {g}: {masks[g].sum() * fine * fine / 1e6:.2f} km2 at 25 m, "
              f"{carea[rc]:.2f} km2 on the {cell} m grid")

    lc, coarse_transform = _warp(WORLDCOVER_URL, cell, Resampling.mode, dtype=np.uint8)
    lc = lc.astype(np.int32)
    codes, counts = np.unique(lc[mask], return_counts=True)
    print("  land cover (WorldCover code: % of cells):",
          {int(a): round(100 * n / mask.sum(), 1) for a, n in zip(codes, counts)})
    np.savez_compressed(
        folder / f"grid_{cell}m.npz", dem=dem, drainage_dem=drainage_dem, mask=mask, landcover=lc,
        cell_size_m=float(cell), gauge_names=np.array(list(gauges)), gauge_cells=np.array(list(gauges.values())),
        gauge_area_km2=np.array([masks[g].sum() * fine * fine / 1e6 for g in gauges]),
    )
    for name, data, nodata, dtype in (("dem", np.where(mask, dem, -9999.0), -9999.0, "float32"),
                                      ("landcover", np.where(mask, lc, 0), 0, "int32")):
        with rasterio.open(folder / f"{name}_{cell}m.tif", "w", driver="GTiff", height=mask.shape[0],
                           width=mask.shape[1], count=1, dtype=dtype, crs="EPSG:27700",
                           transform=coarse_transform, nodata=nodata) as dst:
            dst.write(data.astype(dtype), 1)
    return gauges


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell-size", type=int, default=100, help="Model grid cell size (m)")
    p.add_argument("--rainfall-csv", type=Path, default=None,
                   help="Newby rain gauge CSV with columns timestamp and rainfall_mm (depth per interval, UTC)")
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    args = p.parse_args(argv)
    raw = args.data_dir / "raw"
    args.data_dir.mkdir(parents=True, exist_ok=True)

    print("Flow")
    load_flow(raw).round(6).to_csv(args.data_dir / "flow_hourly.csv", index_label="timestamp")
    print("Weather")
    forcing = build_forcing(load_weather(raw), args.rainfall_csv)
    forcing.to_csv(args.data_dir / "forcing_hourly.csv", index=False)
    by_year = forcing.groupby(forcing.timestamp.dt.year)[["rainfall_mm_h", "pet_mm_h"]].sum().round(0)
    print("  yearly totals (mm; first and last years are part years):")
    print(by_year.to_string())
    build_grid(args.cell_size, args.data_dir)
    print(f"Done: {args.data_dir}")


if __name__ == "__main__":
    main()
