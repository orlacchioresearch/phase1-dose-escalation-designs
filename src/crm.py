"""The Continual Reassessment Method (CRM), one-parameter empiric model.

Dose-toxicity model: P(DLT | dose i) = skeleton_i ** exp(beta), with a
Normal(0, prior_sd^2) prior on beta. After each cohort the posterior mean of
beta is computed by numerical integration over a grid, the per-dose DLT
probabilities are updated, and the next dose is the one whose estimate is
closest to the target (without skipping an untried dose on the way up).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

try:
    from .three_plus_three import TrialResult
except ImportError:
    from three_plus_three import TrialResult


def power_model(skeleton: np.ndarray, beta: float) -> np.ndarray:
    """Per-dose DLT probabilities under the empiric model at log-parameter beta."""
    return np.asarray(skeleton, dtype=float) ** np.exp(beta)


def posterior_mean_beta(skeleton: Sequence[float], doses: Sequence[int],
                        dlts: Sequence[int], prior_sd: float = 1.34,
                        grid=None) -> float:
    """Posterior mean of beta given the per-patient dose/DLT history."""
    skeleton = np.asarray(skeleton, dtype=float)
    doses = np.asarray(doses, dtype=int)
    dlts = np.asarray(dlts, dtype=int)
    if grid is None:
        grid = np.linspace(-4.0, 4.0, 401)
    exp_beta = np.exp(grid)                                # (G,)
    log_post = -(grid ** 2) / (2 * prior_sd ** 2)         # log prior (up to const)
    if len(doses):
        n_d = np.bincount(doses, minlength=len(skeleton))
        y_d = np.bincount(doses, weights=dlts, minlength=len(skeleton))
        for d in range(len(skeleton)):                    # vectorized over the grid
            if n_d[d] == 0:
                continue
            p = np.clip(skeleton[d] ** exp_beta, 1e-12, 1 - 1e-12)
            log_post += y_d[d] * np.log(p) + (n_d[d] - y_d[d]) * np.log(1 - p)
    w = np.exp(log_post - log_post.max())
    w /= w.sum()
    return float(np.sum(grid * w))


def recommend_dose(skeleton, beta_hat: float, target: float,
                   max_tried: int, allow_skip: bool = False) -> int:
    """Dose whose model estimate is closest to target (no skipping by default)."""
    p = power_model(skeleton, beta_hat)
    rec = int(np.argmin(np.abs(p - target)))
    if not allow_skip:
        rec = min(rec, max_tried + 1)
    return min(rec, len(skeleton) - 1)


def simulate_crm(true_probs: Sequence[float], skeleton: Sequence[float],
                 target: float = 0.25, cohort_size: int = 1, n_patients: int = 24,
                 start: int = 0, prior_sd: float = 1.34, rng=None) -> TrialResult:
    """Simulate one CRM trial."""
    rng = np.random.default_rng() if rng is None else rng
    p_true = np.asarray(true_probs, dtype=float)
    skeleton = np.asarray(skeleton, dtype=float)
    n_doses = len(p_true)
    n_pat = [0] * n_doses
    n_dlt = [0] * n_doses
    dose_hist: List[int] = []
    dlt_hist: List[int] = []

    level = start
    max_tried = start
    treated = 0
    while treated < n_patients:
        k = min(cohort_size, n_patients - treated)
        for _ in range(k):
            y = int(rng.random() < p_true[level])
            dose_hist.append(level)
            dlt_hist.append(y)
            n_pat[level] += 1
            n_dlt[level] += y
        treated += k
        max_tried = max(max_tried, level)
        beta_hat = posterior_mean_beta(skeleton, dose_hist, dlt_hist, prior_sd)
        level = recommend_dose(skeleton, beta_hat, target, max_tried)

    beta_hat = posterior_mean_beta(skeleton, dose_hist, dlt_hist, prior_sd)
    mtd = recommend_dose(skeleton, beta_hat, target, n_doses - 1, allow_skip=True)
    return TrialResult(mtd=mtd, n_patients=n_pat, n_dlts=n_dlt)
