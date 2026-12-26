"""What happens to rain before it reaches the soil: leaves and sealed ground.

Each cell (or column) is split into fixed shares:

* **sealed**: roofs and roads.  Rain fills a thin film of puddles, then runs off.
* **canopy**: open ground under leaves.  Rain wets the leaves, then drips through.
* **bare**: open ground without leaves.  Rain lands directly on the soil.

Both stores are simple buckets with a constant rain rate and a constant
evaporation rate over each step.  That case has an exact solution, so the
answer does not depend on how the storm is cut into steps.

All depths are in metres averaged over the **whole cell**, and rates are in m/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bucket_step(store, capacity, rain, evaporation, duration_s):
    """Exact step of a bucket that fills, evaporates and overflows.

    ``rain`` and ``evaporation`` are rates over the area that ``store`` and
    ``capacity`` refer to.  Returns ``(new store, evaporated, overflow,
    wet share of the step)``.
    """
    water = store + rain * duration_s
    demand = evaporation * duration_s
    evaporated = np.minimum(water, demand)
    left = water - evaporated
    new = np.minimum(left, capacity)
    wet = np.divide(evaporated, demand, out=np.where(water > 0.0, 1.0, 0.0), where=demand > 0.0)
    return new, evaporated, left - new, wet


@dataclass
class SurfaceStep:
    """Result of one step.  Depths (m) are averages over the whole cell."""

    ground_rain_m: np.ndarray             # rain and drip reaching open soil
    interception_evaporation_m: np.ndarray
    sealed_evaporation_m: np.ndarray
    sealed_runoff_m: np.ndarray           # over the land surface
    storm_drain_m: np.ndarray
    # Rate (m/s) left to evaporate standing water, and the factors that turn
    # what remains after that into soil evaporation and transpiration demand
    open_demand: np.ndarray
    soil_factor: np.ndarray
    plant_factor: np.ndarray


class LandSurface:
    """Leaf and sealed-ground stores for one or many cells.

    *vegetation* has one ``VegetationType`` (or ``None``) per cell; *sim* is the
    ``SimulationConfig`` with the interception and sealed-surface settings.
    *sealed_fraction* overrides the vegetation values; NaN keeps them.
    """

    def __init__(self, vegetation, sim, sealed_fraction=None):
        if sim.sealed_storage_mm < 0.0:
            raise ValueError("sealed_storage_mm must not be negative.")
        if not 0.0 <= sim.storm_drain_share <= 1.0:
            raise ValueError("storm_drain_share must be between 0 and 1.")
        self.storm_drain_share = float(sim.storm_drain_share)
        n = len(vegetation)
        values = np.zeros((5, n))
        values[0] = 1.0
        cache = {}
        for i, veg in enumerate(vegetation):
            if veg is None:
                continue
            if id(veg) not in cache:
                cover = veg.canopy_cover if veg.rooting_depth_m > 0.0 else 0.0
                cache[id(veg)] = (veg.pet_scale, cover, veg.interception_capacity_mm / 1000.0,
                                  veg.wet_canopy_evaporation_mm_h / 3.6e6, veg.sealed_fraction)
            values[:, i] = cache[id(veg)]
        self.pet_scale, cover, capacity, self.wet_rate, sealed = values
        if sealed_fraction is not None:
            user = np.asarray(sealed_fraction, dtype=float).ravel()
            if user.size != n:
                raise ValueError(f"sealed_fraction has {user.size} values; expected {n}.")
            sealed = np.where(np.isfinite(user), user, sealed)
        if not sim.sealed_surfaces:
            sealed = np.zeros(n)
        if (sealed < 0.0).any() or (sealed > 1.0).any():
            raise ValueError("Sealed fractions must be between 0 and 1.")
        self.sealed = sealed
        self.canopy = (1.0 - sealed) * cover
        self.bare = (1.0 - sealed) * (1.0 - cover)
        self.canopy_capacity_m = self.canopy * capacity * float(sim.interception)
        self.sealed_capacity_m = sealed * sim.sealed_storage_mm / 1000.0
        self.canopy_store = np.zeros(n)
        self.sealed_store = np.zeros(n)

    @property
    def open_share(self) -> np.ndarray:
        """Share of each cell where water can enter the soil."""
        return 1.0 - self.sealed

    def storage_m(self) -> np.ndarray:
        return self.canopy_store + self.sealed_store

    def step(self, rain, pet, duration_s: float) -> SurfaceStep:
        """Advance one forcing step with rain and PET rates (m/s) per cell."""
        rain, pet = np.asarray(rain, float), np.asarray(pet, float)

        # Leaves.  Tall, rough canopies dry faster than reference grass
        holds = self.canopy_capacity_m > 0.0
        leaf_rate = np.where(holds, np.maximum(pet * self.pet_scale, self.wet_rate), 0.0)
        self.canopy_store, leaf_evap, drip, leaf_wet = bucket_step(
            self.canopy_store, self.canopy_capacity_m, rain * self.canopy, leaf_rate * self.canopy, duration_s)
        leaf_wet = np.where(holds, leaf_wet, 0.0)

        # Roofs and roads
        self.sealed_store, sealed_evap, shed, sealed_wet = bucket_step(
            self.sealed_store, self.sealed_capacity_m, rain * self.sealed, pet * self.sealed, duration_s)
        drained = shed * self.storm_drain_share

        # Evaporating power is not used twice: wet leaves do not transpire, and
        # wet roads and leaves leave less for standing water
        busy = np.clip(self.sealed * sealed_wet + self.canopy * leaf_wet, 0.0, 1.0)
        free = 1.0 - busy
        share = np.divide(1.0, free, out=np.zeros_like(free), where=free > 1.0e-12)
        return SurfaceStep(
            ground_rain_m=rain * self.bare * duration_s + drip,
            interception_evaporation_m=leaf_evap, sealed_evaporation_m=sealed_evap,
            sealed_runoff_m=shed - drained, storm_drain_m=drained,
            open_demand=pet * free,
            soil_factor=self.pet_scale * self.bare * share,
            plant_factor=self.pet_scale * self.canopy * (1.0 - leaf_wet) * share)
