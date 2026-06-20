"""The classic 3+3 dose-escalation design.

Rules per dose level (cohorts of 3):

* 0/3 DLT            -> escalate to the next dose
* 1/3 DLT            -> enroll 3 more at the same dose
    * 1/6 total      -> escalate
    * >=2/6 total    -> stop; the MTD is the dose below
* >=2/3 DLT          -> stop; the MTD is the dose below

If the top dose is tolerated, it is taken as the MTD. The MTD is the highest
dose with <=1/6 DLTs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class TrialResult:
    mtd: Optional[int]                 # selected dose index, or None if all toxic
    n_patients: List[int]
    n_dlts: List[int]

    @property
    def total_patients(self) -> int:
        return int(sum(self.n_patients))


def decide_first_cohort(dlts_in_3: int) -> str:
    """Decision after the first 3 patients: 'escalate', 'expand', or 'stop'."""
    if dlts_in_3 == 0:
        return "escalate"
    if dlts_in_3 == 1:
        return "expand"
    return "stop"


def decide_after_expansion(total_dlts_in_6: int) -> str:
    """Decision after expanding to 6 patients: 'escalate' or 'stop'."""
    return "escalate" if total_dlts_in_6 <= 1 else "stop"


def simulate_3plus3(true_probs: Sequence[float], rng=None) -> TrialResult:
    """Simulate one 3+3 trial against the true per-dose DLT probabilities."""
    rng = np.random.default_rng() if rng is None else rng
    p = np.asarray(true_probs, dtype=float)
    n_doses = len(p)
    n_pat = [0] * n_doses
    n_dlt = [0] * n_doses
    level = 0
    mtd: Optional[int] = None

    while True:
        d1 = int(rng.binomial(3, p[level]))
        n_pat[level] += 3
        n_dlt[level] += d1
        action = decide_first_cohort(d1)

        if action == "escalate":
            if level == n_doses - 1:
                mtd = level
                break
            level += 1
        elif action == "expand":
            d2 = int(rng.binomial(3, p[level]))
            n_pat[level] += 3
            n_dlt[level] += d2
            if decide_after_expansion(d1 + d2) == "escalate":
                if level == n_doses - 1:
                    mtd = level
                    break
                level += 1
            else:
                mtd = level - 1 if level > 0 else None
                break
        else:  # stop
            mtd = level - 1 if level > 0 else None
            break

    return TrialResult(mtd=mtd, n_patients=n_pat, n_dlts=n_dlt)
