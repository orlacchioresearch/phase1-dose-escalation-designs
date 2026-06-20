"""Tests for BOIN boundaries / MTD selection and the CRM model."""
import math

import numpy as np

from boin import boin_boundaries, select_mtd, simulate_boin
from crm import (posterior_mean_beta, power_model, recommend_dose, simulate_crm)

SKELETON = [0.05, 0.12, 0.25, 0.40, 0.55]


def test_boin_boundaries_reference_values():
    lam_e, lam_d = boin_boundaries(0.25)
    assert math.isclose(lam_e, 0.197, abs_tol=2e-3)
    assert math.isclose(lam_d, 0.298, abs_tol=2e-3)


def test_select_mtd_closest_to_target():
    # observed rates [0, .167, .5, .833]; closest to 0.25 is dose index 1
    mtd = select_mtd([6, 6, 6, 6], [0, 1, 3, 5], target=0.25,
                     eliminated=[False] * 4)
    assert mtd == 1


def test_boin_simulation_returns_valid_dose():
    res = simulate_boin([0.05, 0.12, 0.25, 0.45, 0.6], target=0.25,
                        n_cohorts=10, rng=np.random.default_rng(1))
    assert res.mtd is None or 0 <= res.mtd < 5
    assert res.total_patients == 30


def test_power_model_equals_skeleton_at_beta_zero():
    assert np.allclose(power_model(SKELETON, 0.0), SKELETON)


def test_posterior_mean_is_prior_mean_without_data():
    assert abs(posterior_mean_beta(SKELETON, [], [])) < 0.05


def test_posterior_shifts_with_observed_toxicity():
    # In the empiric model p = skeleton ** exp(beta) (base < 1), so a *smaller*
    # exp(beta) — i.e. a more negative beta — means higher toxicity.
    # all DLTs at a dose -> high toxicity -> beta < 0
    hot = posterior_mean_beta(SKELETON, [2, 2, 2, 2], [1, 1, 1, 1])
    # no DLTs at a high dose -> low toxicity -> beta > 0
    cold = posterior_mean_beta(SKELETON, [3, 3, 3, 3], [0, 0, 0, 0])
    assert cold > 0 > hot


def test_recommend_dose_targets_the_skeleton():
    # at beta 0 the model equals the skeleton; dose 3 (index 2) is the target
    assert recommend_dose(SKELETON, 0.0, target=0.25, max_tried=4,
                          allow_skip=True) == 2


def test_crm_simulation_returns_valid_dose():
    res = simulate_crm([0.05, 0.12, 0.25, 0.45, 0.6], SKELETON, target=0.25,
                       n_patients=24, rng=np.random.default_rng(2))
    assert 0 <= res.mtd < 5
    assert res.total_patients == 24
