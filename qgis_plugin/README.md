# ThetaFlow QGIS plugin

A QGIS Processing provider that runs the thetaFlow 2-D model
(`simulate_spatial.py`) on a DEM. Each DEM cell is a 1-D Richards-equation soil
column. Cells exchange water by Darcy–Weisbach overland flow (FD8 directions) and by
lateral flow along the water table. Leaves catch rain, sealed ground sheds it, and a
groundwater store and stream channel carry water to an outlet.

After installation the **ThetaFlow** group in the Processing Toolbox contains
three algorithms:

| Algorithm | What it does |
|---|---|
| **Run ThetaFlow spatial simulation** | Builds the inputs, runs the model and loads the result rasters |
| **Prepare / preview model inputs** | Writes the per-layer soil properties and vegetation rasters exactly as the run would use them, so you can check them first |
| **Fetch Open-Meteo weather forcing** | Downloads recent past and forecast weather for an area to a CSV file |

Because the algorithms are Processing algorithms, they also work in batch
mode, in the Graphical Modeler, from the Python console
(`processing.run("thetaflow:run_spatial", {...})`) and from `qgis_process`.

## Installation

```bash
python scripts/build_qgis_plugin.py      # writes dist/thetaflow_qgis.zip
```

In QGIS, choose *Plugins → Manage and Install Plugins → Install from ZIP* and
select `dist/thetaflow_qgis.zip`. The plugin needs QGIS 3.22 or newer
(including QGIS 4.x, Qt6/PyQt6), plus `numpy`, `pandas` and `requests`. The
standard QGIS installers include all three. If a Linux distribution package
lacks pandas, install `python3-pandas`.

**Install Numba too.** It is not part of the QGIS installers. The plugin works without it,
but runs many times slower, on one thread. On Windows, open the *OSGeo4W Shell* that came
with QGIS and run `python -m pip install numba`. On Linux, use the Python that QGIS uses.

**For development**, link the source folder into your QGIS profile instead.
When it runs from the repository, the plugin uses the model modules in the
repository root.

```bash
ln -s "$PWD/qgis_plugin/thetaflow" ~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/thetaflow
```

## Inputs

All rasters are warped onto the DEM grid in memory, so they can have any CRS,
resolution or extent. Categorical rasters (soil type, land cover) use
nearest-neighbour resampling. Continuous rasters (horizon and coefficient
rasters) use bilinear resampling.

### DEM

- The DEM must be in a **projected CRS in metres** with square cells.
- NoData cells are not simulated. Water that flows onto them leaves the domain.
- Every active cell is a full soil column. With Numba, allow about 1 ms per cell per
  hourly step on one core. Keep grids to a few thousand cells, resampling the
  DEM if needed.
- The log reports the expected time remaining as the run proceeds.
- The *Threads* setting (advanced) spreads cells over several cores. It needs Numba.
- Run one simulation at a time in each QGIS window.

### Soil properties and how they change with depth

The base soil properties come from the **soil type raster** and the **soil types
JSON** (the same format as `soil_types_example.json`). Without a soil type
raster, every cell uses a default loam. *How soil properties change with depth*
then selects one of three modes.

**Uniform with depth.** Each cell keeps its base properties throughout the column.

**Horizon rasters.** Add rasters named `<property>_<top>-<bottom>cm` (or
`…m`), for example:

```
ks_0-5cm   ks_5-15cm   ks_15-30cm   theta_s_0-30cm   alpha_0-0.3m
```

- **Property names**:
  - `theta_r`
  - `theta_s` (or `porosity`)
  - `alpha`
  - `n`
  - `ks` (or `ksat`)
  - `l` (pore connectivity)
- **SoilGrids-style suffixes** such as `ks_0-5cm_mean` are accepted.
- **Horizon table**: instead of relying on layer names, you can give a CSV with
  the columns `top_m, bottom_m, property, raster_path`. Relative paths are
  resolved against the CSV's folder.
- **Ks units**: choose m/s, cm/day or mm/h for the Ks rasters.
- **Interpolation**:
  - *Step*: each layer takes the value of the horizon that contains it.
  - *Linear*: values are interpolated between horizon mid-depths.
- **Gaps and missing data**:
  - Layers below the deepest horizon take its values.
  - Any property without a horizon raster, and any NoData cell, keeps the base value.

**Regression with depth.** Each row of the regression table sets one property:

| form | p(z) | coefficient *a* |
|---|---|---|
| `exp` | p0 · exp(−z / a) | e-folding depth (m) |
| `linear` | p0 + a · z | change per metre |
| `power` | p0 · (1 + z)^a | exponent |
| `expr` | any expression | available as `a` |

- `z` is the layer depth (m).
- `p0` is the base (soil-map) value.
- The coefficient can be a number or the name of a raster added under
  *Rasters usable as coefficients / expression variables*, so decay depths can
  vary in space.
- Expressions can use `z`, `p0`, `a` and those raster names (non-alphanumeric
  characters become `_`).
- Expressions can use `+ - * / ** %` and comparisons, plus the functions `exp`,
  `log`, `log10`, `sqrt`, `abs`, `min`, `max`, `clip`, `where` and `tanh`.
  Nothing else is evaluated. Examples:

```
where(z < soil_depth, p0, p0 * 0.01)      # Ks drops below a soil-depth raster
p0 * exp(-z / a) + 1e-7                   # exponential decay with a floor
maximum(p0 - 0.15 * z, 0.3)               # linear decrease, limited to 0.3
```

Values outside the physical ranges are clipped, and the log reports how many:

- `0 ≤ θr < θs ≤ 1`
- `n ≥ 1.01`
- `α > 0`
- `1e-12 ≤ Ks ≤ 1 m/s`

### Land cover and vegetation

Land cover sets six things for each cell:

- the **rooting depth**, which controls root water uptake over the soil layers;
- the **PET scale**, which converts PET to plant water demand;
- the **Darcy–Weisbach friction factor** for overland flow;
- the **depression storage** (microtopography): the depth of surface water a
  cell holds in micro-depressions before any runoff can leave it;
- the **interception capacity**: the rain its leaves can hold;
- the **sealed fraction**: the share under roofs, roads and paving.

These come from `vegetation_types.json`.

- **Land cover raster**: an integer-coded raster, resampled with nearest neighbour.
- **Code mapping**: a preset, or *Custom*. The presets are in `landcover_maps/`
  and the CLI's `--lc-map` accepts the same files:
  - *Built-in order (1–12)*: the CLI default.
  - *UKCEH Land Cover Map*: the 21 target classes.
  - *ESA WorldCover*.
  - *CORINE*: accepts both level-3 codes (111–523) and the Copernicus raster
    GRID_CODE values (1–44).

  *Custom* uses a JSON file (`{"code": "name"}`), a table typed into the dialog,
  or both.
- **Vegetation types**: the bundled types, plus an optional JSON file of your own
  (entries are added, or replace types by name). The *Vegetation type edits*
  table changes single values. For example, `broadleaf_woodland | 2.0`, with the other
  cells left blank, makes woodland roots 2 m deep.
- **Default vegetation**: used for NoData, for codes without a mapping, and for
  every cell when there is no land cover raster. The log lists how many cells
  used it.
- If a rooting depth is deeper than the soil column (layers × thickness), the
  log warns you.
- **Depression storage raster** (optional, mm): replaces the vegetation-type
  depression storage, e.g. from a field survey or a roughness map. NoData
  cells keep the vegetation value. To change a type's value instead, add
  `depression_storage_m` to a vegetation types JSON.

Run *Prepare / preview model inputs* to check the mapping. It writes
`vegetation_class.tif` with a labelled palette, plus `rooting_depth_m.tif`,
`pet_scale.tif`, `friction_factor.tif`, `depression_storage_mm.tif`,
`interception_capacity_mm.tif`, `sealed_fraction.tif` and one `soil_<property>.tif` per
property, with one band per layer.

### Leaves and sealed ground

- **Leaves catch rain**: on by default. Wet leaves evaporate before the plant transpires.
- **Sealed ground raster** (optional): the share of each cell under roofs, roads and paving,
  in percent or as a fraction. It replaces the vegetation-type values, and NoData cells keep
  them. Copernicus Imperviousness is one source. Its NoData code must be set, or the plugin
  reports values above 100 %.
- **Sealed runoff that enters storm drains (%)**: drains lead to the nearest stream cell
  downhill. The rest crosses the land surface and can soak in further on.

The main [README](../README.md#leaves-and-sealed-ground) explains the method and where the
default values come from.

### Base of the soil column

| Choice | What it does |
|---|---|
| Slowly permeable base | drains up to the rate given in mm/day, so water tables can form (default 0.864) |
| Free drainage | deep water table |
| Sealed base | no flow |
| Fixed water table | at the depth you give |

*Lateral conductivity ÷ vertical conductivity* speeds up flow along the water table, for
soils with cracks, pipes or field drains.

### Groundwater, stream, outlet and gauges

- **Groundwater store**: holds water that drains through the base and releases it slowly to
  the stream. When it is off, that water leaves the model.
- **Catchment outlet**: click a point on the main stream. The plugin simulates only the area
  that drains to it, switches the stream on and records discharge. The point moves to the
  largest stream within two cells. The log reports the area, so check it against the area
  you expect.
- **The DEM is already cut to the catchment**: tick this if you clipped the DEM to the
  catchment first. Otherwise water leaves over the cut edge, and much of the area can go
  missing.
- **DEM for stream directions** (optional, advanced): a second DEM, such as one with streams
  burned in. It is used only for stream directions and the catchment outline.
- **Flow gauges**: an optional point layer, with a name field, for other places on the stream.
- **Smallest upslope area with a stream**: controls how far streams reach uphill. Run
  *Prepare / preview model inputs* to see the network first.

A *Spatial config JSON* (advanced) replaces all the column, base, groundwater, stream and
numerics settings in the dialog. An outlet still switches the stream on.

### Weather

Rainfall and PET are in mm/h. The *Weather source* setting chooses between:

- **CSV file**: `timestamp, rainfall_mm_h, pet_mm_h`, the same format as
  `forcing_example.csv`. Without timestamps, each row lasts the default step
  length.
- **Table layer**: any table with those field names, such as a CSV or a
  GeoPackage table loaded in QGIS.
- **Series typed in the table**: short scenarios entered directly in the dialog.
- **Open-Meteo at the DEM centroid**: hourly *recent past* (up to 92 days) plus
  *forecast* (up to 16 days) from the Open-Meteo forecast API. No API key is
  needed. PET is Open-Meteo's hourly FAO-56 reference evapotranspiration, with
  a Hargreaves–Samani estimate from temperature where that is missing.
- **Open-Meteo on a sampled grid**: an n × n grid of points across the DEM
  extent, fetched in one request. Rainfall and PET are interpolated to each cell
  by inverse-distance weighting, which suits DEMs larger than one weather-model
  grid cell.

Every run writes the weather it used to `forcing_used.csv` in the output folder.
For grid runs, the file holds each point's series.

## Outputs

These rasters are on the DEM grid, with NoData outside the DEM:

| File | Bands |
|---|---|
| `theta_mean_final.tif` | column-mean volumetric water content at the end |
| `theta_layers_final.tif` | θ for each soil layer at the end (band description = depth) |
| `theta_mean_timeseries.tif` | column-mean θ for each step (band description = timestamp) |
| `max_flow_depth_m.tif` | maximum overland flow depth |
| `cumulative_runoff_mm.tif` | total infiltration- and saturation-excess runoff generated |
| `cumulative_runon_infiltration_mm.tif` | ponded / run-on surface water that re-infiltrated |
| `cumulative_pond_evaporation_mm.tif` | ponded surface water that evaporated |
| `cumulative_lateral_outflow_mm.tif` | total subsurface lateral outflow |
| `water_table_depth_m.tif` | water table depth at the end (NoData where the base is unsaturated) |
| `cumulative_interception_mm.tif` | rain that evaporated from wet leaves |
| `cumulative_sealed_runoff_mm.tif` | runoff from sealed ground, including what entered drains |
| `stream_network.tif` | stream cells, when the stream is on |

Layers with nothing in them are saved but not loaded.

The output folder also holds:

- `spatial_diagnostics.csv`, the domain means and water balance for each step;
- `discharge.csv`, stream flow (m³/s) at the outlet and gauges, when an outlet is given;
- `forcing_used.csv`;
- if *Also save per-step arrays and render MP4 animations* is on (it needs
  ffmpeg), the per-step `.npy` arrays and the MP4s.

## Changes in 0.2

- New settings: interception, sealed ground, storm drains, base of the column, lateral flow,
  groundwater, stream, outlet and gauges.
- The *Vegetation type edits* table has three more columns. Saved models that fill more than
  one row of it need the rows entering again.
- `urban` now means 80 % sealed with grass between, and there is a new `suburban` type. If
  your own vegetation file sets a low `pet_scale` for `urban` to stand for sealing, remove it.
- Results differ from 0.1, which used an older soil solver.

## Tests

The model-side tests run under any Python. The plugin tests need the QGIS
Python bindings and run the algorithms in a headless QGIS:

```bash
python -m pytest tests                                   # QGIS tests skipped
QT_QPA_PLATFORM=offscreen python3 -m pytest tests        # with QGIS's Python
```
