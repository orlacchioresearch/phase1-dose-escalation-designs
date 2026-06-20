"""The BOIN (Bayesian Optimal Interval) dose-escalation design.

Escalation uses fixed boundaries derived from the target DLT rate: escalate when
the observed rate at the current dose is <= lambda_e, de-escalate when it is
>= lambda_d, otherwise stay. Overly toxic doses are eliminated using a Beta(1,1)
posterior, and the MTD is selected at the end by isotonic regression of the
observed rates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from .special_functions import beta_tail_gt, pava
    from .three_plus_three import TrialResult
except ImportError:
    from special_functions import beta_tail_gt, pava
    from three_plus_three import TrialResult


def boin_boundaries(target: float, phi1_frac: float = 0.6,
                    phi2_frac: float = 1.4) -> Tuple[float, float]:
    """BOIN escalation (lambda_e) and de-escalation (lambda_d) boundaries."""
    phi = target
    phi1, phi2 = phi1_frac * phi, phi2_frac * phi
    lam_e = (math.log((1 - phi1) / (1 - phi))
             / math.log(phi * (1 - phi1) / (phi1 * (1 - phi))))
    lam_d = (math.log((1 - phi) / (1 - phi2))
             / math.log(phi2 * (1 - phi) / (phi * (1 - phi2))))
    return lam_e, lam_d


def select_mtd(n_pat: Sequence[int], n_dlt: Sequence[int], target: float,
               eliminated: Sequence[bool]) -> Optional[int]:
    """Pick the MTD: isotonic-regressed rate closest to the target."""
    n_pat = np.asarray(n_pat, dtype=float)
    n_dlt = np.asarray(n_dlt, dtype=float)
    usable = (n_pat > 0) & (~np.asarray(eliminated, dtype=bool))
    if not usable.any():
        return None
    rates = np.where(n_pat > 0, n_dlt / np.maximum(n_pat, 1), np.nan)
    iso = rates.copy()
    iso[usable] = pava(rates[usable], n_pat[usable])
    candidates = np.where(usable)[0]
    diffs = np.abs(iso[candidates] - target)
    best = candidates[np.argmin(diffs)]
    return int(best)


def simulate_boin(true_probs: Sequence[float], target: float = 0.25,
                  cohort_size: int = 3, n_cohorts: int = 10, start: int = 0,
                  p_elim: float = 0.95, rng=None) -> TrialResult:
    """Simulate one BOIN trial."""
    rng = np.random.default_rng() if rng is None else rng
    p = np.asarray(true_probs, dtype=float)
    n_doses = len(p)
    lam_e, lam_d = boin_boundaries(target)
    n_pat = [0] * n_doses
    n_dlt = [0] * n_doses
    eliminated = [False] * n_doses
    level = start

    for _ in range(n_cohorts):
        d = int(rng.binomial(cohort_size, p[level]))
        n_pat[level] += cohort_size
        n_dlt[level] += d

        # overdose elimination of the current dose (and everything above).
        if n_pat[level] >= 3 and beta_tail_gt(target, 1 + n_dlt[level],
                                              1 + n_pat[level] - n_dlt[level]) > p_elim:
            for j in range(level, n_doses):
                eliminated[j] = True

        phat = n_dlt[level] / n_pat[level]
        if eliminated[level]:
            nxt = level - 1
        elif phat <= lam_e and level < n_doses - 1 and not eliminated[level + 1]:
            nxt = level + 1
        elif phat >= lam_d and level > 0:
            nxt = level - 1
        else:
            nxt = level
        if nxt < 0:                      # all doses too toxic
            return TrialResult(mtd=None, n_patients=n_pat, n_dlts=n_dlt)
        level = nxt

    mtd = select_mtd(n_pat, n_dlt, target, eliminated)
    return TrialResult(mtd=mtd, n_patients=n_pat, n_dlts=n_dlt)
