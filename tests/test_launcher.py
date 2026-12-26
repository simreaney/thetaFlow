import numpy as np
import pandas as pd
import pytest

import simulate_soil_column
import simulate_spatial
import thetaflow

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from spatial_utils import read_dem  # noqa: E402


@pytest.fixture
def captured(monkeypatch):
    calls = {}
    monkeypatch.setattr(simulate_soil_column, "main", lambda argv: calls.update(column=argv))
    monkeypatch.setattr(simulate_spatial, "main", lambda argv: calls.update(spatial=argv))
    return calls


def test_column_mode_passes_args(captured):
    thetaflow.main(["column", "--output-dir", "x"])
    assert captured == {"column": ["--output-dir", "x"]}


def test_column_mode_rejects_vegetation(captured):
    with pytest.raises(SystemExit):
        thetaflow.main(["column", "--vegetation", "wheat"])


def test_vegetation_mode_defaults_to_grass(captured):
    thetaflow.main(["vegetation"])
    assert captured["column"] == ["--vegetation", "grass"]


def test_vegetation_mode_keeps_given_type(captured):
    thetaflow.main(["veg", "--vegetation=wheat"])
    assert captured["column"] == ["--vegetation=wheat"]


def test_2d_mode_dispatches(captured):
    thetaflow.main(["2D", "--dem", "dem.tif"])
    assert captured == {"spatial": ["--dem", "dem.tif"]}


def test_unknown_mode_exits(captured):
    with pytest.raises(SystemExit):
        thetaflow.main(["3d"])


def _write_dem(path, crs, transform, nodata_corner=True):
    n = 8
    rows, cols = np.mgrid[0:n, 0:n]
    z = (100.0 + 2.0 * cols + 0.5 * rows).astype("float32")
    if nodata_corner:
        z[0, 0] = -9999.0
    with rasterio.open(
        path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
        crs=crs, transform=transform, nodata=-9999.0,
    ) as dst:
        dst.write(z, 1)


def test_read_dem_native_resolution_projected(tmp_path):
    path = tmp_path / "dem.tif"
    _write_dem(path, "EPSG:27700", from_origin(400000, 500000, 10, 10))
    dem, meta = read_dem(path, target_cell_size_m=None)
    assert dem.shape == (8, 8)
    assert meta.cell_size_m == pytest.approx(10.0)
    assert np.isnan(dem[0, 0])
    assert dem[7, 7] == pytest.approx(100.0 + 14.0 + 3.5)


def test_read_dem_geographic_is_reprojected_to_utm(tmp_path):
    path = tmp_path / "dem_geo.tif"
    _write_dem(path, "EPSG:4326", from_origin(-1.6, 54.8, 0.001, 0.001))
    dem, meta = read_dem(path, target_cell_size_m=20.0)
    assert meta.crs.to_epsg() == 32630
    assert meta.cell_size_m == 20.0
    assert np.nanmin(dem) >= 100.0 and np.nanmax(dem) <= 118.0


def test_spatial_cli_runs_on_geotiff(tmp_path):
    dem_path = tmp_path / "dem.tif"
    _write_dem(dem_path, "EPSG:27700", from_origin(400000, 500000, 25, 25))
    forcing = tmp_path / "forcing.csv"
    forcing.write_text("rainfall_mm_h,pet_mm_h\n5.0,0.1\n0.0,0.2\n")
    out = tmp_path / "out"
    thetaflow.main([
        "2d", "--dem", str(dem_path), "--forcing", str(forcing),
        "--native-resolution", "--vegetation", "wheat", "--workers", "1",
        "--config", str(tmp_path / "missing.json"), "--output-dir", str(out),
    ])
    assert (out / "spatial_diagnostics.csv").exists()


def test_catchment_cli_with_outlet_and_gauge(tmp_path):
    """--outlet finds the catchment, turns the stream on and reports discharge."""

    r, c = np.mgrid[0:16, 0:13]
    dem = (100.0 + np.abs(c - 6) * 3.0 + (15 - r) * 1.0).astype("float32")
    dem_file = tmp_path / "dem.tif"
    with rasterio.open(dem_file, "w", driver="GTiff", height=16, width=13, count=1, dtype="float32",
                       crs="EPSG:27700", transform=from_origin(350000, 520000, 50, 50)) as dst:
        dst.write(dem, 1)
    forcing = tmp_path / "f.csv"
    pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=6, freq="h"),
                  "rainfall_mm_h": [5.0, 40.0, 40.0, 0.0, 0.0, 0.0], "pet_mm_h": 0.1}).to_csv(forcing, index=False)
    config = tmp_path / "c.json"
    config.write_text('{"cell_size_m": 50, "column": {"nz": 10, "dz_m": 0.1}, '
                      '"channel": {"threshold_km2": 0.03}, "output": {"save_npy_arrays": false}}')
    out = tmp_path / "out"
    x, y = 350000 + 6.5 * 50, 520000 - 14.5 * 50
    simulate_spatial.main([
        "--dem", str(dem_file), "--forcing", str(forcing), "--config", str(config), "--output-dir", str(out),
        "--workers", "1", "--outlet", str(x), str(y), "--gauge", "up", str(x), str(y + 300)])
    d = pd.read_csv(out / "spatial_diagnostics.csv")
    assert d["discharge_outlet_m3_s"].max() > d["discharge_up_m3_s"].max() > 0.0
    np.testing.assert_allclose(d["balance_error_mm"], 0.0, atol=1e-4)


def test_cli_reads_a_sealed_ground_map_in_percent(tmp_path):
    """A finer percent map with a gap is averaged onto the model grid."""
    def write(name, data, size, nodata=None):
        with rasterio.open(tmp_path / name, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
                           count=1, dtype="float32", crs="EPSG:27700", nodata=nodata,
                           transform=from_origin(350000, 520000, size, size)) as dst:
            dst.write(data.astype("float32"), 1)
        return str(tmp_path / name)

    fine = np.tile([[100.0, 0.0], [100.0, 0.0]], (4, 4))      # half sealed at 50 m
    fine[:2, :2] = 255.0                                      # no data: use the vegetation type
    write("dem.tif", 100.0 - np.arange(16).reshape(4, 4), 50)
    (tmp_path / "f.csv").write_text("rainfall_mm_h,pet_mm_h\n10.5,0\n")
    (tmp_path / "c.json").write_text('{"cell_size_m": 50, "column": {"nz": 10, "dz_m": 0.1}, '
                                     '"output": {"save_npy_arrays": false}}')
    simulate_spatial.main([
        "--dem", str(tmp_path / "dem.tif"), "--forcing", str(tmp_path / "f.csv"),
        "--config", str(tmp_path / "c.json"), "--output-dir", str(tmp_path / "out"), "--workers", "1",
        "--sealed", write("sealed.tif", fine, 25, nodata=255.0), "--sealed-percent"])
    d = pd.read_csv(tmp_path / "out" / "spatial_diagnostics.csv")
    # 15 of 16 cells are half sealed; each sheds 10.5 mm less a 0.5 mm film
    assert d["sealed_runoff_mm"].iloc[0] == pytest.approx(15 / 16 * 0.5 * 10.0, rel=1e-6)
