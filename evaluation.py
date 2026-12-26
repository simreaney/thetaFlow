"""Goodness-of-fit scores for simulated against observed streamflow."""

from __future__ import annotations

import numpy as np


def _paired(obs, sim):
    o, s = np.asarray(obs, float).ravel(), np.asarray(sim, float).ravel()
    if o.shape != s.shape:
        raise ValueError("obs and sim must have the same length.")
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 2:
        raise ValueError("Fewer than two paired values.")
    return o[ok], s[ok]


def nse(obs, sim) -> float:
    """Nash–Sutcliffe efficiency: 1 is perfect, 0 is no better than the mean."""
    o, s = _paired(obs, sim)
    return float(1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def log_nse(obs, sim) -> float:
    """NSE of log flows, which weights low flows.  A small offset (1 % of the
    observed mean) allows for zeros (Pushpalatha et al. 2012)."""
    o, s = _paired(obs, sim)
    eps = 0.01 * o.mean()
    return nse(np.log(o + eps), np.log(np.maximum(s, 0.0) + eps))


def kge(obs, sim) -> float:
    """Kling–Gupta efficiency (Gupta et al. 2009): 1 is perfect.

    Using the observed mean as the simulation scores about -0.41.
    """
    o, s = _paired(obs, sim)
    r = np.corrcoef(o, s)[0, 1] if s.std() > 0 else 0.0
    return float(1.0 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def percent_bias(obs, sim) -> float:
    """Volume error in %; positive means the model gives too much flow."""
    o, s = _paired(obs, sim)
    return float(100.0 * (s.sum() - o.sum()) / o.sum())


def baseflow_index(flow, alpha: float = 0.975) -> float:
    """Share of flow that is slow flow (Lyne–Hollick filter, one pass)."""
    q = np.asarray(flow, float)
    if not np.all(np.isfinite(q)):
        raise ValueError("flow must not contain gaps.")
    quick = np.zeros_like(q)
    for i in range(1, q.size):
        quick[i] = min(max(alpha * quick[i - 1] + 0.5 * (1 + alpha) * (q[i] - q[i - 1]), 0.0), q[i])
    return float(1.0 - quick.sum() / q.sum())


def summary(obs, sim) -> dict[str, float]:
    return {"NSE": nse(obs, sim), "logNSE": log_nse(obs, sim), "KGE": kge(obs, sim),
            "PBIAS_%": percent_bias(obs, sim)}
