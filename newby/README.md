# Newby Beck

Newby Beck is a 13.7 km² grassland catchment in the River Eden Demonstration Test
Catchments, Cumbria. This folder prepares its data and scores thetaFlow against
observed flow.

```bash
pip install -r requirements.txt
python newby/prepare_newby.py --cell-size 100     # downloads and cleans the data
python newby/run_newby.py --cell-size 100 --start 2012-10-01 --end 2012-12-31
```

Results go to `newby/results/`: `flows.csv` (observed and simulated flow at three
gauges), `report.json` (scores and water balance) and `spatial_diagnostics.csv`.
Neither the data nor the results are stored in git.

## Data and credit

- **Flow and weather:** Haygarth, P., Reaney, S.M., Quinn, P. et al., *River Eden
  Demonstration Test Catchment river flow and nutrient time series monitoring dataset*,
  Zenodo, [10.5281/zenodo.15828175](https://doi.org/10.5281/zenodo.15828175), CC BY 4.0.
- **Elevation:** Copernicus DEM GLO-30.
- **Land cover:** ESA WorldCover 2021, CC BY 4.0.

## Using your own rainfall

The record has no rain gauge at Newby. **Dacre Beck's** station, about 18 km west, stands
in for it. To use a local gauge:

```bash
python newby/prepare_newby.py --cell-size 100 --rainfall-csv my_gauge.csv
```

The file needs two columns, `timestamp` and `rainfall_mm`.

## Cleaning applied

- Rain values of 7999 are an undocumented fault code and are removed.
- Gaps at Dacre are filled from the Pow station, then with zero (105 hours).
- 135 days of stuck readings at the mitigation gauge are removed.

## First results (not calibrated)

October to December 2012, first 14 days left out of the scores.
`settings_uncalibrated.json` uses textbook clay loam everywhere.

| Model | Grid | NSE | log NSE | KGE | Volume error | Slow-flow share |
|---|---|---|---|---|---|---|
| Observed | | | | | | 0.66 |
| Before: no route from soil to stream | 300 m | −0.40 | −30.8 | −0.28 | −97 % | – |
| Now | 300 m | −3.16 | −1.23 | −0.47 | +29 % | 0.32 |
| Now | 100 m | −2.92 | −0.82 | −0.43 | +29 % | 0.33 |

**The new model's NSE is worse, and should not be read as progress on fit.** The old model
barely produced any flow, which costs less NSE than flow at the wrong time. What has
changed is that water now reaches the stream by all three routes, and the balance closes.

These runs include leaf interception. It changes little here, because the catchment is almost
all grass.

The textbook soil sheds too much rain over the surface. Three sensitivity runs at 300 m
show that the model can behave more like the catchment:

| Change | NSE | log NSE | KGE | Volume error | Slow-flow share |
|---|---|---|---|---|---|
| Base 5× more permeable | −0.60 | 0.30 | 0.34 | −12 % | 0.70 |
| Soil 10× and base 5× more permeable | −0.12 | 0.39 | 0.41 | −14 % | 0.79 |
| Soil 10× more permeable, lateral multiplier 200 | −0.12 | 0.47 | 0.45 | +27 % | 0.72 |

These were not fitted, and they are not recommended settings. They show which parameters
matter: soil conductivity, base conductivity and the lateral multiplier. They also show
that quite different settings give similar scores, so calibration needs uncertainty ranges.

## The input data do not balance yet

This check uses only the data, with no model (100 m grid area, October to September):

| Year | Rain (Dacre) | Potential ET | Observed flow | Unexplained |
|---|---|---|---|---|
| 2011/12 | 1606 mm | 342 mm | 695 mm | 569 mm |
| 2012/13 | 1322 mm | 376 mm | 708 mm | 239 mm |
| 2013/14 | 1578 mm | 393 mm | 976 mm | 209 mm |

Rain exceeds flow plus the most that could evaporate, every year. Possible reasons: Newby
gets less rain than Dacre, the station's evapotranspiration is too low, the catchment area
is too large, or water leaves underground. A closed-balance model must turn that extra rain
into flow, so **settle this with local rainfall before calibrating**. Otherwise the
soil parameters will be bent to hide it.

## Known limits

- **Rainfall** 18 km away is the largest uncertainty. Storms often differ.
- **Evapotranspiration** from the station data is only 340–390 mm a year, which looks low
  for Cumbria.
- **Catchment area** depends on where the outlet sits inside the published gauge box,
  about ±5 %.
- The control sub-catchment's location is inferred, because its file has no label.
- The record has **no soil moisture or water table data**, so only flow can be tested.
