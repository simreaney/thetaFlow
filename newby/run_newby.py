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
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import evaluation  # noqa: E402
from simulate_soil_column import SoilProperties, _process_forcing_df  # noqa: E402
from simulate_spatial import load_spatial_config, run_spatial_simulation  # noqa: E402
from spatial_utils import load_code_map  # noqa: E402

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell-size", type=int, default=300)
    p.add_argument("--start", default="2012-10-01")
    p.add_argument("--end", default="2012-12-31")
    p.add_argument("--warmup-days", type=int, default=14, help="Days left out of the scores")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Threads")
    p.add_argument("--settings", type=Path, default=HERE / "settings_uncalibrated.json",
                   help="Spatial configuration JSON with a \"soil\" section")
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = p.parse_args(argv)

    grid = np.load(args.data_dir / f"grid_{args.cell_size}m.npz")
    forcing = pd.read_csv(args.data_dir / "forcing_hourly.csv", parse_dates=["timestamp"])
    forcing = forcing[(forcing.timestamp >= args.start)
                      & (forcing.timestamp < pd.Timestamp(args.end) + pd.Timedelta(days=1))]
    forcing = _process_forcing_df(forcing.reset_index(drop=True), 1.0)
    observed = pd.read_csv(args.data_dir / "flow_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")

    cfg = load_spatial_config(args.settings)
    cfg.cell_size_m = float(args.cell_size)
    cfg.save_npy_arrays = False
    soil = SoilProperties(**json.loads(args.settings.read_text())["soil"])
    cfg.channel.enabled = True
    mask = grid["mask"]
    gauges = {str(n): (int(r), int(c)) for n, (r, c) in zip(grid["gauge_names"], grid["gauge_cells"])}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_spatial_simulation(
            dem=grid["dem"], landcover_codes=grid["landcover"], soil_codes=None,
            veg_json_path=ROOT / "vegetation_types.json", soil_types_json_path=None,
            code_to_veg_name=load_code_map(ROOT / "landcover_maps" / "esa_worldcover.json"),
            forcing_uniform=forcing, forcing_gridded=None, cfg=cfg, output_dir=args.output_dir,
            n_workers=args.workers, soil_list_override=[soil] * mask.size, default_vegetation="grass",
            active_mask=mask, render_animations=False, keep_step_grids=False,
            outlet=gauges["outlet"], gauges=gauges, drainage_dem=grid["drainage_dem"],
        )
    wall = time.monotonic() - started
    d = res["diagnostics"]
    area_m2 = mask.sum() * args.cell_size**2
    index = pd.DatetimeIndex(forcing.timestamp.dt.tz_localize(None))
    keep = index >= index[0] + pd.Timedelta(days=args.warmup_days)
    flows = pd.DataFrame(index=index)
    for name, series in res["discharge_m3_s"].items():
        flows[f"{name}_observed_m3_s"] = observed[name].reindex(index)
        flows[f"{name}_simulated_m3_s"] = series
    flows.to_csv(args.output_dir / "flows.csv")
    scores = {}
    for name in res["discharge_m3_s"]:
        obs, sim = flows[f"{name}_observed_m3_s"], flows[f"{name}_simulated_m3_s"]
        if obs[keep].notna().sum() > 48:
            scores[name] = {k: round(v, 3) for k, v in evaluation.summary(obs[keep], sim[keep]).items()}
            if obs[keep].notna().all():   # the slow-flow filter needs an unbroken record
                scores[name]["baseflow_index_observed"] = round(evaluation.baseflow_index(obs[keep]), 2)
                scores[name]["baseflow_index_simulated"] = round(evaluation.baseflow_index(sim[keep]), 2)
    report = {
        "cells": int(mask.sum()), "hours": len(index), "wall_s": round(wall, 1), "scores": scores,
        "observed_flow_mm": round(float(observed["outlet"].reindex(index).sum() * 3600 / area_m2 * 1000), 1),
        "balance_mm": {c: round(float(d[c].sum()), 2) for c in d.columns if c.endswith("_mm")
                       and c != "surface_storage_mm"},
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
