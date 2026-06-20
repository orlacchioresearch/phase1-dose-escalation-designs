"""Tests for isotonic regression (PAVA) and the Beta posterior tail."""
import math

import numpy as np

from special_functions import beta_tail_gt, pava


def test_pava_leaves_monotone_input_unchanged():
    assert np.allclose(pava([1, 2, 3, 4]), [1, 2, 3, 4])


def test_pava_pools_violators():
    assert np.allclose(pava([3, 1, 2]), [2, 2, 2])
    assert np.allclose(pava([1, 3, 2, 4]), [1, 2.5, 2.5, 4])


def test_pava_is_weighted_mean_within_blocks():
    # heavy weight on the second point pulls the pooled value toward it
    out = pava([2.0, 0.0], weights=[1.0, 3.0])
    assert np.allclose(out, [0.5, 0.5])


def test_beta_tail_uniform():
    # Beta(1,1) is uniform: P(p > 0.25) = 0.75
    assert math.isclose(beta_tail_gt(0.25, 1, 1), 0.75, abs_tol=1e-9)


def test_beta_tail_concentrates_with_evidence():
    # 5 DLTs in 5 -> Beta(6,1): P(p > 0.25) is essentially 1
    assert beta_tail_gt(0.25, 6, 1) > 0.99
    # 0 DLTs in 8 -> Beta(1,9): P(p > 0.25) is small
    assert beta_tail_gt(0.25, 1, 9) < 0.10
