#!/usr/bin/env python3
"""Run thetaFlow on Newby Beck and score it against observed outlet flow.

    python newby/prepare_newby.py --cell-size 300
    python newby/run_newby.py --cell-size 300 --start 2012-10-01 --end 2012-12-31
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import evaluation  # noqa: E402
from simulate_soil_column import ColumnConfig, SoilProperties, _process_forcing_df  # noqa: E402
from simulate_spatial import SpatialConfig, run_spatial_simulation  # noqa: E402
from spatial_utils import load_code_map  # noqa: E402

# Uncalibrated clay loam from soil_types_example.json
SOIL = SoilProperties(0.095, 0.41, 1.9, 1.31, 7.22e-7, 0.5)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell-size", type=int, default=300)
    p.add_argument("--start", default="2012-10-01")
    p.add_argument("--end", default="2012-12-31")
    p.add_argument("--warmup-days", type=int, default=14, help="Days left out of the scores")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = p.parse_args(argv)

    grid = np.load(args.data_dir / f"grid_{args.cell_size}m.npz")
    forcing = pd.read_csv(args.data_dir / "forcing_hourly.csv", parse_dates=["timestamp"])
    forcing = forcing[(forcing.timestamp >= args.start)
                      & (forcing.timestamp < pd.Timestamp(args.end) + pd.Timedelta(days=1))]
    forcing = _process_forcing_df(forcing.reset_index(drop=True), 1.0)
    observed = pd.read_csv(args.data_dir / "flow_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")

    cfg = SpatialConfig(cell_size_m=float(args.cell_size), column=ColumnConfig(nz=20, dz_m=0.05))
    cfg.simulation.max_substep_seconds = 300.0
    cfg.save_npy_arrays = False
    mask = grid["mask"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_spatial_simulation(
            dem=grid["dem"], landcover_codes=grid["landcover"], soil_codes=None,
            veg_json_path=ROOT / "vegetation_types.json", soil_types_json_path=None,
            code_to_veg_name=load_code_map(ROOT / "landcover_maps" / "esa_worldcover.json"),
            forcing_uniform=forcing, forcing_gridded=None, cfg=cfg, output_dir=args.output_dir,
            n_workers=args.workers, soil_list_override=[SOIL] * mask.size, default_vegetation="grass",
            active_mask=mask, render_animations=False,
        )
    wall = time.monotonic() - started
    d = res["diagnostics"]
    area_m2 = mask.sum() * args.cell_size**2
    index = pd.DatetimeIndex(forcing.timestamp.dt.tz_localize(None))
    sim = pd.Series(d["surface_outflow_mm"].to_numpy() / 1000.0 * area_m2 / 3600.0, index=index)
    obs = observed["outlet"].reindex(index)
    keep = index >= index[0] + pd.Timedelta(days=args.warmup_days)
    scores = evaluation.summary(obs[keep], sim[keep])
    pd.DataFrame({"observed_m3_s": obs, "simulated_m3_s": sim}).to_csv(args.output_dir / "outlet_flow.csv")
    terms = ["rainfall_mm", "soil_et_mm", "pond_evaporation_mm", "surface_outflow_mm", "drainage_mm",
             "net_lateral_out_mm", "soil_storage_change_mm", "surface_storage_change_mm", "balance_error_mm"]
    report = {"cells": int(mask.sum()), "hours": len(forcing), "wall_s": round(wall, 1),
              "scores": {k: round(v, 3) for k, v in scores.items()},
              "observed_flow_mm": round(float(obs.sum() * 3600 / area_m2 * 1000), 1),
              "balance_mm": {t: round(float(d[t].sum()), 2) for t in terms}}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
