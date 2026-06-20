"""Special functions and isotonic regression for the dose-escalation designs.

* ``beta_tail_gt`` — posterior probability P(p > phi) for a Beta(a, b) via the
  regularized incomplete beta function (used by BOIN's overdose elimination).
* ``pava`` — pool-adjacent-violators isotonic regression (used to select the MTD
  from monotone-increasing DLT-rate estimates).

Standard library + NumPy only; no SciPy.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 300, 3.0e-16, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lf = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log(1.0 - x))
    front = math.exp(lf)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_tail_gt(threshold: float, alpha: float, beta: float) -> float:
    """P(p > threshold) for p ~ Beta(alpha, beta)."""
    return 1.0 - regularized_incomplete_beta(alpha, beta, threshold)


def pava(values: Sequence[float], weights: Sequence[float] = None) -> np.ndarray:
    """Pool-adjacent-violators isotonic (non-decreasing) regression."""
    y = np.asarray(values, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    n = y.size
    # each block: [value, weight]
    vals = list(y.copy())
    wts = list(w.copy())
    idx = [[i] for i in range(n)]
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1] + 1e-15:           # violation -> pool
            new_w = wts[i] + wts[i + 1]
            new_v = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / new_w
            vals[i] = new_v
            wts[i] = new_w
            idx[i] = idx[i] + idx[i + 1]
            del vals[i + 1], wts[i + 1], idx[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(n)
    for v, members in zip(vals, idx):
        for m in members:
            out[m] = v
    return out
