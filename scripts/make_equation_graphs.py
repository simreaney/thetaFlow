#!/usr/bin/env python3
"""Draw the README's equation graphs from the model's own functions.

    python scripts/make_equation_graphs.py        # writes assets/equation_graphs/*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import richards  # noqa: E402
from simulate_soil_column import (  # noqa: E402
    SoilProperties, VEGETATION_LIBRARY, hydraulic_conductivity, theta_from_head,
)

OUT = ROOT / "assets" / "equation_graphs"
COLOURS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MM_H = 1000.0 * 3600.0
SOILS = {
    "Sand": SoilProperties(0.045, 0.43, 14.5, 2.68, 8.25e-5),
    "Loam": SoilProperties(0.078, 0.43, 3.6, 1.56, 2.89e-6),
    "Clay loam": SoilProperties(0.095, 0.41, 1.9, 1.31, 7.22e-7),
}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def _figure(name: str, title: str, xlabel: str, ylabel: str, lines: dict, **axes_settings) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for (label, (x, y)), colour in zip(lines.items(), COLOURS):
        ax.plot(x, y, color=colour, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, **axes_settings)
    if len(lines) > 1:
        ax.legend()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    gradient = np.linspace(-3, 1, 50)
    _figure("darcy_flux_response", "Water flows down until suction pulls it back up",
            "Head gradient ∂h/∂z (m per m, depth positive downward)", "Flux q (mm/h, positive downward)",
            {f"K = {k:g} mm/h": (gradient, -k * (gradient - 1.0)) for k in (1, 3, 6)})

    suction = np.logspace(-2, 3, 300)
    _figure("van_genuchten_retention", "Fine soils hold on to water at higher suction",
            "Suction −h (m)", "Water content θ (m³/m³)",
            {n: (suction, theta_from_head(-suction, s)) for n, s in SOILS.items()}, xscale="log", ylim=(0, 0.5))

    _figure("mualem_conductivity", "Sand conducts best when wet and worst when dry",
            "Suction −h (m)", "Conductivity K (mm/h)",
            {n: (suction, hydraulic_conductivity(-suction, s) * MM_H) for n, s in SOILS.items()},
            xscale="log", yscale="log", ylim=(1e-9, 1e3))

    angle = np.linspace(0, 30, 50)
    _figure("slope_lateral_flow", "Lateral flow grows with slope and wetness (loam, L = 50 m, 1 m deep)",
            "Slope angle (degrees)", "Lateral throughflow (mm/h)",
            {f"h = {h:g} m": (angle, float(hydraulic_conductivity(np.array([h]), SOILS["Loam"])[0])
                              * np.sin(np.deg2rad(angle)) / 50.0 * MM_H) for h in (0.0, -0.05, -0.2)})

    # Infiltration capacity under heavy rain, from the solver itself
    minutes = np.arange(2, 361, 2)
    curves = {}
    for start in (-10.0, -1.0, -0.3):
        head, rate = np.full(100, start), []
        for _ in minutes:
            step = richards.advance(head, SOILS["Loam"], 0.01, 120.0, rain_m_per_s=40.0 / MM_H,
                                    max_substep_s=30.0)
            head = step.head_m
            rate.append(step.infiltration_m / 120.0 * MM_H)
        curves[f"start at h = {start:g} m"] = (minutes / 60.0, rate)
    _figure("infiltration_under_heavy_rain", "Infiltration falls towards Ks (loam, rain 40 mm/h, Ks 10 mm/h)",
            "Time (hours)", "Infiltration (mm/h)", curves, ylim=(0, 43))

    head = -np.logspace(-3, 2.4, 400)
    grass, wheat = (VEGETATION_LIBRARY[v].stress_heads_m for v in ("grass", "wheat"))
    _figure("feddes_stress", "Roots stop taking up water when soil is too wet or too dry",
            "Suction −h (m)", "Share of demand met",
            {"Grass": (-head, [richards._feddes(h, *grass) for h in head]),
             "Wheat": (-head, [richards._feddes(h, *wheat) for h in head])}, xscale="log", ylim=(0, 1.05))

    h = np.linspace(-1.5, 0.3, 300)
    free = hydraulic_conductivity(np.minimum(h, 0.0), SOILS["Loam"]) * MM_H
    _figure("lower_boundary", "A slowly permeable base limits drainage, so water tables can form (loam)",
            "Pressure head at the base h (m)", "Drainage (mm/h)",
            {"Free drainage": (h, free), "Limited drainage, 0.5 mm/h": (h, np.minimum(free, 0.5))})
    print(f"Wrote {len(list(OUT.glob('*.png')))} graphs to {OUT}")


if __name__ == "__main__":
    main()
