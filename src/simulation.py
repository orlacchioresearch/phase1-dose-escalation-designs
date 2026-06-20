"""Monte-Carlo operating characteristics for the dose-escalation designs.

Runs many simulated trials of a design against a known dose-toxicity scenario
and summarizes: probability of correctly selecting the MTD (PCS), the full dose
selection distribution, the average number of patients, the fraction of patients
treated at or above the true MTD, and the observed DLT rate.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np


def true_mtd_index(true_probs: Sequence[float], target: float) -> int:
    """The dose whose true DLT probability is closest to the target."""
    return int(np.argmin(np.abs(np.asarray(true_probs, dtype=float) - target)))


def run_design(sim_fn: Callable, true_probs: Sequence[float], n_trials: int,
               seed: int = 0) -> List:
    """Run ``sim_fn(true_probs, rng)`` ``n_trials`` times with a seeded RNG."""
    rng = np.random.default_rng(seed)
    return [sim_fn(true_probs, rng) for _ in range(n_trials)]


def operating_characteristics(results: List, true_probs: Sequence[float],
                              target: float) -> Dict[str, float]:
    """Summarize a list of TrialResult objects into operating characteristics."""
    p = np.asarray(true_probs, dtype=float)
    n_doses = len(p)
    mtd_true = true_mtd_index(p, target)

    sel = np.zeros(n_doses)
    none_count = 0
    total_pat = 0
    at_or_above = 0
    total_dlt = 0
    for r in results:
        if r.mtd is None:
            none_count += 1
        else:
            sel[r.mtd] += 1
        n_pat = np.asarray(r.n_patients)
        total_pat += n_pat.sum()
        at_or_above += n_pat[mtd_true:].sum()
        total_dlt += np.asarray(r.n_dlts).sum()

    n = len(results)
    return {
        "true_mtd_dose": mtd_true + 1,
        "pcs": sel[mtd_true] / n,
        "selection_distribution": (sel / n).round(3).tolist(),
        "prob_no_selection": none_count / n,
        "avg_n_patients": total_pat / n,
        "pct_at_or_above_mtd": 100.0 * at_or_above / total_pat,
        "observed_dlt_rate": total_dlt / total_pat,
    }
