<p align="center">
  <img src="assets/banner.svg" alt="ThetaFlow banner" width="900"/>
</p>

<p align="center">
  <img src="assets/logo.svg" alt="ThetaFlow logo" width="120"/>
</p>

# ThetaFlow: A Richards equation simulator for vadose-zone dynamics.


ThetaFlow simulates water moving through soil, over hillslopes and into streams.
One tested soil engine (`richards.py`) drives two uses:

- **Single column** for teaching and process studies: infiltration, water tables,
  drainage, evaporation and root uptake in a vertical soil profile.
- **Catchment** for simulation: a grid of the same soil columns, linked by overland
  flow, lateral flow along the water table, groundwater and a stream channel.

Start with [`tutorial.ipynb`](tutorial.ipynb) for the column, and
[`newby/`](newby/README.md) for a real catchment with observed flow.

## What the Model Solves

- Darcy's law for the flux between soil layers
- Conservation of water in every layer, over saturated and unsaturated soil alike
- Nonlinear relationships for `theta(h)` and `K(h)`

State variables at each soil layer are:

- `h` (pressure head, m): negative in unsaturated soil, positive below a water table
- `theta` (volumetric water content, m3/m3)

## Model Equations

### 1) Mixed-form Richards equation (1D vertical)

In continuous form, the model follows:

$$
\frac{\partial \theta}{\partial t} = -\frac{\partial q}{\partial z}
$$

with Darcy flux:

$$
q = -K(h)\left(\frac{\partial h}{\partial z} - 1\right)
$$

Variable definitions for this equation pair:

- $\theta$: volumetric water content ($\mathrm{m^3\,m^{-3}}$)
- $t$: time (s)
- $z$: vertical coordinate, positive downward (m)
- $q$: vertical Darcian water flux (m/s), positive downward
- $h$: pressure head (m)
- $K(h)$: unsaturated hydraulic conductivity as a function of head (m/s)
- the $-1$ is gravity: depth is positive downward, so water at uniform head drains at $q = K$
- $\partial/\partial t$: partial derivative with respect to time
- $\partial/\partial z$: partial derivative with respect to depth

Line graph: Darcy flux response ($q$ vs hydraulic gradient for several $K$ values)

![Darcy flux response](assets/equation_graphs/darcy_flux_response.png)

### 2) van Genuchten water retention curve

Effective saturation:

$$
S_e = \frac{\theta - \theta_r}{\theta_s - \theta_r}
$$

For unsaturated conditions (`h < 0`):

$$
S_e(h) = \left[1 + (\alpha |h|)^n\right]^{-m}, \quad m = 1 - \frac{1}{n}
$$

Then:

$$
\theta(h) = \theta_r + S_e(h)(\theta_s - \theta_r)
$$

Variable definitions for van Genuchten retention:

- $S_e$: effective saturation (dimensionless)
- $\theta$: volumetric water content ($\mathrm{m^3\,m^{-3}}$)
- $\theta_r$: residual volumetric water content ($\mathrm{m^3\,m^{-3}}$)
- $\theta_s$: saturated volumetric water content ($\mathrm{m^3\,m^{-3}}$)
- $h$: pressure head (m)
- $\alpha$: inverse air-entry parameter ($\mathrm{m^{-1}}$)
- $n$: shape parameter (dimensionless)
- $m$: van Genuchten parameter, $m=1-1/n$ (dimensionless)
- $|h|$: absolute value of pressure head

Line graph: requested view with $S_e$ on y-axis and $\theta$ on x-axis

![van Genuchten Se versus theta](assets/equation_graphs/van_genuchten_retention.png)

For saturated/ponded conditions (`h >= 0`), the implementation caps to $S_e = 1$ and
$\theta = \theta_s$ (subject to numerical clipping near exact bounds).

### 3) Mualem-van Genuchten hydraulic conductivity

$$
K(S_e) = K_s S_e^l\left[1 - \left(1 - S_e^{1/m}\right)^m\right]^2
$$

Variable definitions for conductivity equation:

- $K(S_e)$: unsaturated hydraulic conductivity (m/s)
- $K_s$: saturated hydraulic conductivity (m/s)
- $S_e$: effective saturation (dimensionless)
- $l$: Mualem pore-connectivity parameter (dimensionless)
- $m$: van Genuchten parameter, $m=1-1/n$ (dimensionless)

Line graph: conductivity response ($K$ on y-axis, $S_e$ on x-axis)

![Mualem van Genuchten conductivity versus Se](assets/equation_graphs/mualem_conductivity.png)

### 4) Hillslope lateral throughflow (single column)

This simple term is for the 1-D column only. The catchment model uses the
water-table slope instead ([see below](#lateral-flow-along-the-water-table)).

For a soil block on slope angle $\beta$, the model computes layer-wise lateral
throughflow as:

$$
q_{lat,i} = K_i\sin(\beta)
$$

and applies it as a storage sink:

$$
\left(\frac{\partial\theta_i}{\partial t}\right)_{lat} = -\frac{q_{lat,i}}{L}
$$

where:

- $q_{lat,i}$: lateral throughflow flux in layer $i$ (m/s)
- $K_i$: unsaturated hydraulic conductivity at layer $i$ (m/s)
- $\beta$: slope angle (`simulation.slope_angle_deg`, degrees)
- $L$: hillslope flow path length (`simulation.hillslope_flow_path_m`, m)
- $\theta_i$: volumetric water content in layer $i$ ($\mathrm{m^3\,m^{-3}}$)

The equivalent profile-integrated lateral throughflow reported in diagnostics is:

$$
q_{lat,eq} = \sum_i \frac{q_{lat,i}\,\Delta z}{L}
$$

Line graph: impact of slope angle on lateral throughflow

![Impact of slope on lateral throughflow](assets/equation_graphs/slope_lateral_flow.png)

## Numerical Implementation

`richards.py` solves the mixed form with the method of Celia et al. (1990), using
Newton iteration:

$$
\frac{\theta_i^{new} - \theta_i^{old}}{\Delta t} + S_s\frac{h_i^{+,new} - h_i^{+,old}}{\Delta t}
= \frac{q_{i-1/2} - q_{i+1/2}}{\Delta z} - \frac{K_i\sin\beta}{L} - U_i
$$

- All fluxes are taken at the **end** of the sub-step (implicit), so the solver stays
  stable where an explicit one needs very small steps.
- $S_s$ is specific storage (`specific_storage_per_m`) and acts only on positive
  pressure $h^+ = \max(h, 0)$. It lets saturated soil carry pressure.
- $U_i$ is root uptake, taken from the state at the start of the sub-step.
- Conductivity between layers is the arithmetic mean.
- Within 1 cm of saturation, $K$ follows a straight line. The Mualem curve has an
  infinite slope there for fine soils (compare Vogel et al. 2001).

Each forcing step is split into adaptive sub-steps. Their length is set by the moisture
change (`max_dtheta_per_substep`), by how fast the iteration converges, and by
`max_substep_seconds`.

The compiled version needs [Numba](https://numba.pydata.org). Without it the same code
runs as plain Python, with the same results but far more slowly.

### How it is checked

`tests/` compares the engine with:

- the exact hydrostatic profile above and below a water table;
- the steady infiltration profile above a water table;
- an independent solver (SciPy BDF) for rain into dry, layered soil;
- the Dupuit–Forchheimer water table between two streams;
- Darcy flow between two cells, normal depth in the channel, and the exact
  groundwater recession;
- the full water balance, in every configuration.

It has **not** been compared with HYDRUS-1D.

## Boundary Conditions and Forcing

### Upper boundary

The atmosphere asks for a flux: rain, plus any standing water, minus evaporation.
The soil can limit it both ways.

$$
q_{top} = \min\left(P + \frac{d}{\Delta t} - E,\;
\bar K_s\left[\frac{d - h_1}{\Delta z/2} + 1\right]\right)
$$

- $P$: rainfall, $E$: evaporation demand on the soil surface, $d$: depth of standing water
- $h_1$: pressure head in the top layer
- $\bar K_s$: mean of $K_s$ and the top layer's conductivity

What this means in practice:

- **Infiltration excess**: rain falls faster than the soil can take it.
- **Saturation excess**: the profile fills from below, so the limit drops to what drains.
- **Seepage**: with the water table above the surface the limit is negative, and water
  comes out.
- **Dry soil**: evaporation is limited by the flux the soil can deliver to a surface at
  $h = -150$ m.

There is no separate infiltration equation. Earlier versions used Green–Ampt.

![Infiltration under heavy rain](assets/equation_graphs/infiltration_under_heavy_rain.png)

Water that does not enter the soil stands on the surface up to `max_ponding_m`, then
runs off.

### Leaves and sealed ground

Before rain reaches the soil, each column is split into three fixed parts
(`land_surface.py`).

| Part | Share | What happens to rain |
|---|---|---|
| **Sealed** (roofs, roads) | `sealed_fraction` | fills a thin film (`sealed_storage_mm`), then runs off |
| **Under leaves** | open ground × `canopy_cover` | wets the leaves, then drips through |
| **Bare** | the rest | lands on the soil |

**Wet leaves.** The leaves are a bucket of size $S$ = `interception_capacity_mm`. It fills
at the rain rate $P$ and dries at the rate $E_w$. What does not fit drips to the ground.

$$
\frac{dC}{dt} = P - E_w - D, \qquad 0 \le C \le S, \qquad
E_w = \max\left(PET \times \text{PET scale},\; E_{min}\right)
$$

- $C$ is the water on the leaves and $D$ is drip.
- $E_{min}$ = `wet_canopy_evaporation_mm_h`. Trees are tall and rough, so they take heat
  from the wind and dry even in winter, when PET is close to zero. It is 0.15 mm/h for
  conifers, 0.07 mm/h for broadleaf woodland and 0 for everything else.
- **Wet leaves do not transpire.** For short vegetation, interception therefore replaces
  transpiration and adds almost nothing to total evaporation. For woodland it adds a lot.
- The step is solved exactly, so results do not depend on how a storm is cut into steps.

The tree values are **estimates**. They were chosen so that a wet Cumbrian record (1500 mm
a year) loses 32 % of its rain on conifers and 21 % on broadleaves. Forest Research gives
25–45 % and 10–25 % for the UK. Use local values if you have them. Leaf fall is not modelled.

**Sealed ground.** Water enters and leaves the soil only through the open share, so the
soil's infiltration limit is multiplied by $1 - $ `sealed_fraction`. In the 2-D model,
runoff from sealed ground crosses the land surface and can soak in further downhill. A share
of it, `storm_drain_share`, goes to storm drains instead (see
[Storm drains](#storm-drains)).

`urban` is 80 % sealed and `suburban` 50 %, in line with the CORINE limits: continuous urban
fabric is over 80 % sealed, discontinuous is 30–80 %. The open part is grass.

To switch these off, set `"interception": false` or `"sealed_surfaces": false` under
`simulation` in the configuration file.

### Root water uptake

Transpiration demand is shared over the rooting depth. Root density falls linearly to
zero at `rooting_depth_m`. Each layer meets its share times a stress factor
(Feddes et al. 1978):

![Feddes stress factor](assets/equation_graphs/feddes_stress.png)

`stress_heads_m` holds the four corner heads for each vegetation type: too wet, wet limit,
dry limit and wilting. `canopy_cover` sets how much of the demand is transpiration; the
rest is soil evaporation. Uptake lost in a stressed layer is not made up by other layers.

### Lower boundary

Choose with `simulation.lower_boundary`:

| Value | Meaning | Extra setting |
|---|---|---|
| `free_drainage` | water leaves at $q = K(h)$ (deep water table) | – |
| `no_flow` | sealed base | – |
| `water_table` | fixed water table | `water_table_depth_m` |
| `limited_drainage` | free drainage up to a maximum, so water can build up | `base_conductivity_m_per_s` |

![Lower boundary](assets/equation_graphs/lower_boundary.png)

The column default is `free_drainage`. The catchment default is `limited_drainage` at
$10^{-8}$ m/s (about 0.9 mm/day), because without a slow base no water table can form.

## Worked Example (One Time Step)

This section shows one approximate hand-calculation using the provided example settings.
Values are rounded for readability.

Given from [soil_properties_example.json](soil_properties_example.json):

- $\theta_r = 0.065$
- $\theta_s = 0.41$
- $\alpha = 3.6\ \text{m}^{-1}$
- $n = 1.56 \Rightarrow m = 1 - 1/n \approx 0.359$
- $K_s = 1.5\times10^{-5}\ \text{m/s}$
- $l = 0.5$

Initial condition:

- $h = -1.0\ \text{m}$ everywhere

Forcing during a rainy hour from [forcing_example.csv](forcing_example.csv):

- rainfall $= 4\ \text{mm/h}$
- PET $= 0.10\ \text{mm/h}$

Converted fluxes:

$$
P = \frac{4}{1000\times3600} \approx 1.11\times10^{-6}\ \text{m/s}
$$

$$
PET = \frac{0.10}{1000\times3600} \approx 2.78\times10^{-8}\ \text{m/s}
$$

### Step 1: Moisture from pressure head

At $h=-1$ m, $(\alpha|h|)^n = 3.6^{1.56} \approx 7.38$, so:

$$
S_e = [1 + 7.38]^{-0.359} \approx 0.466, \qquad
\theta = 0.065 + 0.466\times(0.41-0.065) \approx 0.226
$$

### Step 2: Conductivity

$$
K = K_s S_e^l\left[1-(1-S_e^{1/m})^m\right]^2
\approx 1.5\times10^{-5}\times 0.00136
\approx 2.0\times10^{-8}\ \text{m/s}
$$

That is 0.07 mm/h, over 50 times less than the rain. Gravity alone cannot carry the rain
away, so the surface must wet up.

### Step 3: What the top layer does

The top 1 cm layer gains nearly all of the net rain (3.9 mm/h). In the first minute that is:

$$
\Delta\theta \approx \frac{\Delta t}{\Delta z}\,q_{top}
= \frac{60}{0.01}\times 1.08\times10^{-6} \approx 0.0065
$$

As it wets, two things push water down: $K$ rises steeply (to about 2 mm/h at
$h=-0.3$ m), and suction in the dry soil below pulls. The implicit solver finds the
moisture and fluxes that satisfy both at once.

### Step 4: Result after one hour

| Depth (cm) | 0.5 | 2.5 | 4.5 | 6.5 | 8.5 | 13.5 |
|---|---|---|---|---|---|---|
| θ | 0.299 | 0.283 | 0.266 | 0.249 | 0.237 | 0.227 |

- All 4 mm of rain went in. A wetting front has reached about 10 cm.
- Below it, the soil is still at its starting moisture of 0.226.

## Inputs

### 1) Soil and model configuration (JSON)

Use `soil_properties_example.json` as a template.

Key fields:

- `soil.theta_r`: residual volumetric water content
- `soil.theta_s`: saturated volumetric water content
- `soil.alpha_per_m`: van Genuchten alpha (1/m)
- `soil.n`: van Genuchten n
- `soil.ks_m_per_s`: saturated hydraulic conductivity (m/s)
- `soil.pore_connectivity`: Mualem pore-connectivity parameter (often ~0.5)
- `column.nz`: number of soil layers (nodes)
- `column.dz_m`: layer thickness (m)
- `simulation.initial_head_m`: initial pressure head (m), or
- `simulation.initial_water_table_depth_m`: start at rest above and below this water table
- `simulation.default_dt_hours`: used when forcing does not provide explicit timing
- `simulation.lower_boundary`: see [Lower boundary](#lower-boundary)
- `simulation.max_ponding_m`: water that can stand on the surface before running off
- `simulation.max_dtheta_per_substep`: moisture change aimed for in a sub-step (default 0.01);
  lower is slower and more accurate
- `simulation.max_substep_seconds`, `simulation.min_substep_seconds`: limits on the sub-step
- `simulation.specific_storage_per_m`: elastic storage of saturated soil (default 1e-4)
- `simulation.slope_angle_deg`: hillslope angle for lateral throughflow (degrees, default 6)
- `simulation.hillslope_flow_path_m`: representative lateral flow path length (m)

Recommended checks when supplying parameters:

- Ensure `theta_r < theta_s`
- Typical `n > 1`
- `ks_m_per_s` should be physically consistent with texture/structure
- Use thin layers (1–2 cm) near the surface when infiltration excess matters. Thick
  layers smooth out the wetting front

Older files with `min_theta_buffer` or `green_ampt_wetting_front_suction_m` still load;
both settings are ignored.

### 2) Forcing time series (CSV)

Use `forcing_example.csv` as a template.

Required columns:

- `rainfall_mm_h`
- `pet_mm_h`

Optional timing columns:

- `timestamp` (preferred)
- `dt_hours` (if `timestamp` is not provided)

If neither is provided, `default_dt_hours` from JSON is used.

Unit conventions:

- Rainfall and PET are in mm/h
- Internally converted to m/s
- Time output is in elapsed hours

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you are using conda, create/activate your environment first, then run:

```bash
pip install -r requirements.txt
```

## Run

### Choosing a model mode

`thetaflow.py` switches between the three model set-ups with a single word:

| Mode | What it runs |
|---|---|
| `column` | 1-D soil column, no vegetation |
| `vegetation` | 1-D soil column with root-zone water uptake (`--vegetation`, default `grass`) |
| `2d` | 2-D spatial model; topography read from a DEM GeoTIFF (`--dem`) |

```bash
python thetaflow.py column --forcing-csv forcing_example.csv --output-dir outputs
python thetaflow.py vegetation --vegetation wheat --output-dir outputs_wheat
python thetaflow.py 2d --dem dem.tif --forcing forcing_example.csv --output-dir outputs_2d
python thetaflow.py 2d --synthetic          # 2-D run on a synthetic hillslope
```

Everything after the mode is passed to `simulate_soil_column.py` (`column`,
`vegetation`) or `simulate_spatial.py` (`2d`); use `python thetaflow.py <mode> --help`
to list the options. In `2d` mode the DEM:

- is resampled to `cell_size_m` from the config, or `--cell-size 25`, or kept at
  its own resolution with `--native-resolution`;
- is reprojected to the local UTM zone if it is in longitude/latitude (e.g. EPSG:4326),
  so cells are square and in metres;
- has its NoData cells excluded from the simulation.

`--vegetation TYPE` sets the vegetation for every cell when no land-cover
GeoTIFF is given. The scripts can also be run directly, as below.

```bash
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --forcing-csv forcing_example.csv \
  --output-dir outputs
```

Custom paths are fully supported via these command-line arguments.

### Running with a vegetation type

To include root-zone water uptake, specify a vegetation type with `--vegetation`.
The model distributes ET demand across the rooting depth rather than removing water
from the surface layer only.

```bash
# List all available vegetation types with rooting depths
python simulate_soil_column.py --list-vegetation

# Simulate with wheat (1 m rooting depth)
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --forcing-csv forcing_example.csv \
  --vegetation wheat \
  --output-dir outputs_wheat

# Simulate with broadleaf woodland (1.5 m rooting depth)
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --forcing-csv forcing_example.csv \
  --vegetation broadleaf_woodland \
  --output-dir outputs_woodland
```

Available vegetation types (see also `vegetation_types.json`):

| Name | Rooting depth (m) | PET scale | Leaves hold (mm) | Sealed | Description |
|---|:---:|:---:|:---:|:---:|---|
| `grass` | 0.30 | 1.00 | 0.5 | 0 % | Short managed or natural grass sward |
| `broadleaf_woodland` | 1.50 | 1.10 | 1 | 0 % | Deciduous broadleaf trees (oak, ash, beech, etc.) |
| `coniferous_woodland` | 1.20 | 1.05 | 1.2 | 0 % | Evergreen coniferous plantation or native forest |
| `moorland` | 0.20 | 0.70 | 0.8 | 0 % | Upland heath and blanket bog dominated by heather and sedge |
| `wheat` | 1.00 | 1.00 | 0.6 | 0 % | Winter or spring wheat cereal crop |
| `maize` | 1.20 | 1.15 | 0.6 | 0 % | Silage or grain maize |
| `oilseed_rape` | 0.90 | 1.00 | 0.6 | 0 % | Winter oilseed rape (canola) |
| `sugar_beet` | 1.00 | 1.00 | 0.6 | 0 % | Sugar beet root crop |
| `potato` | 0.60 | 1.05 | 0.6 | 0 % | Potato tuber crop |
| `bare_soil` | 0.00 | 0.30 | 0 | 0 % | No vegetation; evaporation from soil surface only |
| `urban` | 0.30 | 1.00 | 0.5 | 80 % | Dense built-up area: mostly sealed, the rest is grass |
| `suburban` | 0.30 | 1.00 | 0.5 | 50 % | Houses with gardens: about half sealed, the rest is grass |
| `shrubland` | 0.80 | 0.90 | 0.8 | 0 % | Scrub, heath-scrub and transitional woodland-shrub |
| `open_water` | 0.00 | 1.00 | 0 | 0 % | Lakes, rivers and sea (placeholder: the soil column is not a water body) |

When `--vegetation` is not specified, the model falls back to the original
surface-layer-only evaporation behaviour.

### Using an X-ray scanner porosity profile

thetaFlow can read a depth–porosity profile measured by an X-ray (CT) scanner
and use it to replace the uniform saturated water content (θ_s) in the soil
config with a per-layer value that reflects the real pore structure of the core.

The CSV file must contain two columns:

| Column | Description |
|--------|-------------|
| `depth_m` | Depth below surface in metres (non-negative, sorted ascending) |
| `porosity` | Total porosity at that depth (0 < porosity < 1) |

Additional columns are ignored.  An example file (`xray_porosity_example.csv`) is
included with the repository.

```bash
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --xray-porosity-csv xray_porosity_example.csv \
  --output-dir outputs_xray

# Combine with vegetation and live weather
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --xray-porosity-csv xray_porosity_example.csv \
  --vegetation grass \
  --openmeteo-lat 51.5 \
  --openmeteo-lon -1.8 \
  --output-dir outputs_xray_weather
```

Porosity measurements are linearly interpolated onto the column grid.  Depths
outside the measurement range are filled by nearest-neighbour extrapolation
(the shallowest / deepest measured value).

### Running with Open-Meteo forecast forcing

Instead of a CSV, you can drive the simulation directly from
[Open-Meteo](https://open-meteo.com/) — a free, open-source weather API that
requires no API key.  This combines historical observed data with up to 16 days
of hourly forecast.

```bash
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --openmeteo-lat 51.5 \
  --openmeteo-lon -1.8 \
  --output-dir outputs_forecast

# Combine with a vegetation type
python simulate_soil_column.py \
  --soil-config soil_properties_example.json \
  --openmeteo-lat 51.5 \
  --openmeteo-lon -1.8 \
  --vegetation wheat \
  --output-dir outputs_forecast_wheat
```

The `--forcing-csv` and `--openmeteo-lat`/`--openmeteo-lon` options are mutually exclusive.

PET is Open-Meteo's own hourly FAO-56 reference evapotranspiration. Where that is
missing, it is estimated from temperature with the Hargreaves–Samani equation. To use
station radiation, humidity and wind, see `pet.penman_monteith_hourly`.

## Outputs

Generated in `outputs/`:

- `soil_moisture_profiles.csv`: depth-wise moisture/head/conductivity at each forcing step
- `water_balance_diagnostics.csv`: rainfall, PET, estimated AET, infiltration/runoff, bottom drainage, and lateral throughflow
- `moisture_heatmap.png`: time-depth moisture visualization

### `soil_moisture_profiles.csv` columns

- `step`: forcing step index
- `time_hours`: elapsed simulation time (h)
- `timestamp`: timestamp if provided in forcing
- `depth_m`: node depth from surface (m)
- `theta`: volumetric water content (m3/m3)
- `theta_s`: saturated water content at this node (m3/m3); equals the interpolated X-ray porosity when `--xray-porosity-csv` is used, otherwise the uniform soil value
- `head_m`: pressure head (m)
- `conductivity_m_per_s`: unsaturated hydraulic conductivity (m/s)

### `water_balance_diagnostics.csv` columns

Rates are **averages over each step**, so rate × `duration_hours` gives the total in mm.

- `duration_hours`, `slope_angle_deg`, `rainfall_mm_h`, `pet_mm_h`
- `aet_mm_h` (all evaporation), split into `transpiration_mm_h`, `soil_evaporation_mm_h`,
  `interception_mm_h` (from wet leaves) and `sealed_evaporation_mm_h`
- `infiltration_mm_h` (water entering the soil; negative when water seeps out)
- `runoff_mm_h` (water leaving over the surface), of which `sealed_runoff_mm_h` is from
  sealed ground
- `cumulative_infiltration_mm`
- `surface_net_downward_flux_mm_h`
- `bottom_drainage_mm_h`
- `lateral_throughflow_mm_h`
- `ponded_mm`, `leaf_water_mm`, `water_table_depth_m` (empty when the base is unsaturated)
- `storage_change_mm`, `balance_error_mm` (should be close to zero)

## Visualization

`moisture_heatmap.png` is a depth-time map of `theta`:

- x-axis: simulation time (h)
- y-axis: depth (m, increasing downward)
- color: volumetric moisture

The figure now also includes time series panels for:

- rainfall
- runoff
- lateral throughflow (`lateral_throughflow_mm_h`)
- mean column moisture

This quickly shows infiltration fronts, redistribution, and drying periods.

## Key Variable Relationship Graph

The diagram below summarizes how forcing and soil parameters control fluxes, state
updates, and reported outputs.

```mermaid
flowchart LR
	A["Rainfall and PET"] --> LS["Leaves and sealed ground"]
	LS --> O
	LS --> B["Surface boundary<br/>rain, ponding, evaporation"]
	C["Soil properties<br/>theta_r, theta_s, alpha, n, l, K_s"] --> D["theta(h) and K(h)"]
	V["Vegetation<br/>roots, stress heads"] --> E
	B --> E["Richards equation<br/>one soil column"]
	D --> E
	L["Lower boundary"] --> E
	E --> F["theta(z, t), h(z, t)<br/>water table"]
	E --> H["Water balance<br/>infiltration, runoff, ET, drainage"]
	F --> M["Lateral flow along the water table"]
	M --> E
	H --> O["Overland flow"]
	H --> G["Groundwater"]
	M --> S["Stream channel and gauges"]
	O --> S
	G --> S
```

## Assumptions and Limitations

- One pore system: no macropores or preferential flow
- No hysteresis in the retention curve, no frozen soil and no snow
- Soil properties can vary with depth (X-ray porosity, horizon rasters, regressions), but
  layers all have the same thickness
- Root uptake lost in a stressed layer is not made up elsewhere
- Leaves have the same capacity all year, and stemflow is not separated from drip
- Storm drains have no size limit and carry water to the stream within the same step
- Vegetation stress heads for woodland and moorland are generic estimates
- Lateral flow needs a water table standing on the column base; a water table perched
  higher up drains vertically only

---

## 2-D Spatial Module

The optional `simulate_spatial.py` module extends each grid cell to a full 1-D
Richards-equation soil column and routes water between cells using FD8
multiple-flow-direction routing and Darcy–Weisbach overland-flow velocity.

### Files

| File | Purpose |
|---|---|
| `simulate_spatial.py` | Main 2-D simulation driver (CLI entry point) |
| `richards.py` | The soil engine, shared with the 1-D column |
| `catchment.py` | Overland flow, lateral flow, groundwater and stream channel |
| `land_surface.py` | Leaf interception and sealed ground, shared with the 1-D column |
| `terrain.py` | Drainage network, upslope area, catchment outline |
| `pet.py`, `evaluation.py` | Evapotranspiration formulas; scores against observed flow |
| `newby/` | Newby Beck: data preparation and a scored run |
| `spatial_utils.py` | GeoTIFF I/O, FD8 weights, friction and depression storage |
| `spatial_visualise.py` | MP4 animation and PNG snapshot generation |
| `soil_types_example.json` | Example soil-type definitions (keyed by integer raster code) |
| `spatial_config_example.json` | Example spatial configuration |
| `vegetation_types.json` | Updated with `darcy_weisbach_f` per vegetation type |

### Physics overview

Every cell runs the soil engine described above. Cells are linked by overland flow,
lateral flow, groundwater and the stream.

#### FD8 multiple-flow routing (Freeman 1991)

Flow is distributed to all downslope neighbours proportional to:

$$
w_i = \frac{\max(\tan\beta_i,\, 0)^p}{\sum_j \max(\tan\beta_j,\, 0)^p}, \quad p = 1.1
$$

FD8 routing is applied to surface water.

#### Darcy–Weisbach overland-flow velocity

$$
v = \sqrt{\frac{8\,g\,R\,S}{f}}
$$

where $R = h$ (flow depth, thin-sheet assumption), $S$ = DEM-derived slope,
and $f$ is the Darcy–Weisbach friction factor (defaults from
`vegetation_types.json`, overridable in `spatial_config_example.json`).

Overland flow depth is advanced by an explicit continuity scheme:

$$
\frac{\partial h}{\partial t} = q_{runoff} + q_{in} - q_{out}
$$

The update is split into CFL-stable substeps ($v\,\Delta t / \Delta x \le 0.5$,
checked against the depth reached by the end of each substep so a dry surface
is not advanced over a whole forcing step in one go).  Within each substep
the FD8 directions and slopes are recomputed from the **water surface**
($z + h$), so depressions in the DEM fill and then spill instead of trapping
or losing water.  Edge cells with no lower neighbour are outlets; water
reaching cells outside the active (DEM NoData) mask leaves the domain.

#### Microtopography (depression storage threshold)

Sub-grid surface roughness — tussocks, plough furrows, tyre ruts, litter —
holds water in micro-depressions before any runoff can leave a cell.  This is
represented by a depression storage depth $d_s$: only the depth above it is
mobile,

$$
h_{mob} = \max(h - d_s,\, 0), \qquad q_{out} = \frac{v(h_{mob})\,h_{mob}}{\Delta x}
$$

so no water leaves a cell until $h > d_s$.  Water held in storage stays on
the cell and keeps infiltrating.  $d_s$ comes from `depression_storage_m` in
`vegetation_types.json` (1.5 mm urban to 10 mm moorland), falls back to the
config value `depression_storage_m`, can be overridden per vegetation name
with `depression_storage_overrides`, or replaced by a raster
(`depression_storage_grid` argument / the QGIS "depression storage" input).

#### Lateral flow along the water table

Water moves between side neighbours down the slope of the **water table**, not of the
ground:

$$
Q = T\,\Delta H, \qquad T = m \sum_{\text{saturated layers}} K_s\,\Delta z
$$

- $\Delta H$: difference in water-table elevation between the two cells
- $T$: transmissivity of the uphill cell
- $m$: `lateral_ks_multiplier`, the ratio of lateral to vertical conductivity. Real
  hillslopes often need values well above 1, because of soil structure, pipes and drains

The step is implicit, and each column's own storage curve sets how far its water table
moves. Water that no longer fits comes out at the surface as return flow.

Lateral flow and the soil columns take turns every `lateral_step_seconds` (default 15
minutes). In tests, taking turns only once an hour lost about 15 % of the seepage to
streams; 15 minutes was within about 5 % of a much shorter step.

#### Groundwater

With `groundwater.enabled`, water draining through the column base enters a linear store
under each cell and leaves it at a rate of storage / `residence_days`. This baseflow
joins the stream at the first channel cell downhill. Without it, drainage leaves the
model.

#### Stream channel

With `channel.enabled` (or `--outlet`), cells with an upslope area above
`channel.threshold_km2` carry a stream:

- overland flow reaching a channel cell enters the stream;
- the stream drains the soil beside it when the water table is above the stream bed
  (`bed_depth_m`); it never feeds water back;
- flow is routed downstream as a kinematic wave with Manning's equation, in a wide
  channel of width `width_coefficient_m` × area^`width_exponent`.

Discharge (m³/s) is recorded at the outlet and at any gauge. With an outlet set, no water
crosses the other edges of the catchment.

#### Storm drains

`simulation.storm_drain_share` is the share of sealed runoff that enters storm drains
(0 to 1, default 0). Drains lead to the first stream cell downhill. If the stream is off, the
water leaves the model as `storm_drain_outflow_mm`.

#### Surface–subsurface coupling

Wet leaves and sealed ground use their share of PET first. Standing water (run-on and
depression storage) evaporates next. Only the PET left over drives soil evaporation and transpiration. The column is then offered
rain plus the remaining standing water, so routed water can infiltrate downslope.

### Water balance

`spatial_diagnostics.csv` holds the domain-mean balance of every step, in mm:

`rainfall = soil_et + pond_evaporation + interception + sealed_evaporation
+ surface_outflow + channel_outflow + groundwater_outflow + storm_drain_outflow
+ changes in soil, surface, groundwater, channel, leaf and sealed storage`

Without the groundwater store, `drainage` is a loss too. `balance_error_mm` is what is
left over, and should be close to zero.

### Installation

```bash
pip install rasterio scipy
# ffmpeg required for MP4 export:
# conda install ffmpeg   OR   apt-get install ffmpeg
```

### Quick-start (synthetic test)

```bash
python simulate_spatial.py --synthetic --synthetic-size 10 --output-dir outputs_2d/
```

This runs a 10 × 10 synthetic hillslope grid with example rainfall forcing and
writes arrays, diagnostics CSV, and MP4 animations to `outputs_2d/`.

### Usage with real data

```bash
python simulate_spatial.py \
  --dem dem.tif \
  --landcover landcover.tif \
  --soilmap soilmap.tif \
  --soil-types soil_types_example.json \
  --veg-types vegetation_types.json \
  --lc-map landcover_code_map.json \
  --forcing forcing.csv \
  --config spatial_config_example.json \
  --output-dir outputs_2d/ \
  --workers 8
```

Use `--forcing-dir path/` instead of `--forcing` for spatially distributed
forcing (directory of `rainfall_NNNNN.tif` / `pet_NNNNN.tif` pairs).

To simulate a catchment with a stream, give its outlet in map coordinates. Points snap to
the largest stream within two cells:

```bash
python simulate_spatial.py --dem dem.tif --forcing forcing.csv \
  --config spatial_config_example.json \
  --outlet 359500 521300 --gauge upper 358200 521900 --output-dir outputs_2d/
```

The run prints the catchment area it found, so check it. Normally water can leave at every
edge of the data. If the DEM is **already cut to the catchment**, add `--dem-is-catchment`, or
much of the area may appear to drain away over the cut edge. Coarse cells also blur the
boundary. `--drainage-dem` takes a second DEM, such as one with streams burned in, that is used
only for stream directions and the catchment outline.

`--workers` sets the number of threads. The former `--gpu` option was removed: it gave
different answers from the CPU.

#### Sealed ground map (`--sealed`)

A GeoTIFF of the sealed share of each cell (0 to 1). It replaces the vegetation-type values,
and gaps keep them. Add `--sealed-percent` for maps in percent, such as Copernicus
Imperviousness.

#### Land-cover code map (`--lc-map`)

A JSON file mapping integer raster codes to vegetation names:

```json
{"1": "grass", "2": "broadleaf_woodland", "3": "urban", "4": "bare_soil"}
```

Keys must match codes in the land-cover GeoTIFF; values must match `name`
fields in `vegetation_types.json`. Keys starting with `_` (e.g. `"_comment"`)
are ignored. Ready-made maps for the UKCEH Land Cover Map, ESA WorldCover and
CORINE are in `landcover_maps/`.

#### Soil-type JSON (`--soil-types`)

Each integer code maps to van Genuchten / Mualem parameters:

```json
{
  "soil_types": {
    "1": {"name": "sandy_loam", "theta_r": 0.045, "theta_s": 0.43,
          "alpha_per_m": 7.5, "n": 1.89, "ks_m_per_s": 1.23e-5}
  }
}
```

### Outputs

| File | Description |
|---|---|
| `theta_mean_NNNNN.npy` | Mean column θ per cell at step N |
| `flow_depth_NNNNN.npy` | Overland flow depth (m) at step N |
| `flow_vx_NNNNN.npy` | East component of flow vector |
| `flow_vy_NNNNN.npy` | North component of flow vector |
| `spatial_diagnostics.csv` | Domain-mean diagnostics per timestep, with the full water balance (mm) and `discharge_<gauge>_m3_s` |
| `soil_moisture.mp4` | Soil moisture animation (hillshade underlay) |
| `overland_flow.mp4` | Flow depth + quiver-arrow animation |
| `combined.mp4` | Side-by-side combined animation |
| `snapshots/snapshot_NNNNN.png` | Static PNG snapshots (optional) |

### Spatial configuration (`spatial_config_example.json`)

Key settings:

| Key | Default | Description |
|---|---|---|
| `cell_size_m` | 50 | Grid cell size in metres |
| `simulation.lower_boundary` | `limited_drainage` | See [Lower boundary](#lower-boundary) |
| `simulation.base_conductivity_m_per_s` | 1e-8 | Fastest drainage through the column base (m/s) |
| `simulation.interception`, `.sealed_surfaces` | on, on | See [Leaves and sealed ground](#leaves-and-sealed-ground) |
| `simulation.sealed_storage_mm`, `.storm_drain_share` | 0.5, 0 | Film on sealed ground; share of its runoff that enters drains |
| `lateral_ks_multiplier` | 1.0 | Lateral over vertical saturated conductivity |
| `lateral_step_seconds` | 900 | Longest time between lateral exchanges |
| `groundwater.enabled`, `.residence_days`, `.initial_storage_mm` | off, 60, 0 | Groundwater store |
| `channel.enabled`, `.threshold_km2`, `.manning_n`, `.bed_depth_m` | off, 0.25, 0.05, 1.0 | Stream channel |
| `fd8_exponent` | 1.1 | FD8 slope exponent (Freeman 1991) |
| `darcy_weisbach_f_overrides` | `{}` | Per-name friction factor overrides |
| `depression_storage_m` | 0.0 | Microtopographic depression storage (m) for vegetation types without a value |
| `depression_storage_overrides` | `{}` | Per-name depression storage overrides (m) |
| `output.animation_fps` | 4 | Frames per second for MP4 |
| `output.quiver_stride` | 2 | Quiver arrow density (1 = every cell) |
| `output.snapshot_interval_steps` | 1 | Steps between PNG snapshots (0 = off) |

## QGIS Plugin

`qgis_plugin/thetaflow` is a QGIS Processing plugin that runs the 2-D model on
a DEM from inside QGIS. It adds these options to the command-line workflow:

- soil properties that vary with depth, from horizon rasters (`ks_0-5cm`,
  `theta_s_15-30cm`, …) or from regression equations (exponential, linear,
  power or a free-form expression, with constant or raster coefficients);
- a catchment outlet and flow gauges picked on the map, with a stream, groundwater store,
  leaf interception, sealed ground and storm drains;
- land-cover presets for UKCEH LCM, ESA WorldCover and CORINE, with vegetation
  parameters editable in the dialog;
- weather from a CSV file, a QGIS table, a series typed into the dialog, or
  Open-Meteo recent past + forecast data (at the DEM centroid, or on a sampled
  grid interpolated to cells).

Build the installable ZIP with `python scripts/build_qgis_plugin.py`. See
[`qgis_plugin/README.md`](qgis_plugin/README.md) for details.

The supporting model modules are:

| File | Purpose |
|---|---|
| `soil_depth.py` | Depth profiles from horizon grids or regressions (safe expression evaluator) |
| `weather_grid.py` | Open-Meteo centroid and sampled-grid forcing (IDW interpolation) |
| `landcover_maps/` | Land-cover code → vegetation presets |

`SoilProperties` fields may now be per-layer arrays, and
`run_spatial_simulation` accepts per-cell soil profiles, an active-cell mask,
a default vegetation type and a progress/cancel callback. It also returns the
result grids. The QGIS dialog does not offer the stream channel or groundwater yet.
