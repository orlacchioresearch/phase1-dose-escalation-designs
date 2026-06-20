"""3+3 design: decision rules and deterministic boundary cases."""
import numpy as np

from three_plus_three import (decide_after_expansion, decide_first_cohort,
                              simulate_3plus3)


def test_first_cohort_rules():
    assert decide_first_cohort(0) == "escalate"
    assert decide_first_cohort(1) == "expand"
    assert decide_first_cohort(2) == "stop"
    assert decide_first_cohort(3) == "stop"


def test_expansion_rules():
    assert decide_after_expansion(1) == "escalate"
    assert decide_after_expansion(2) == "stop"


def test_non_toxic_doses_escalate_to_top():
    res = simulate_3plus3([0.0, 0.0, 0.0], rng=np.random.default_rng(0))
    assert res.mtd == 2                      # top dose tolerated
    assert res.n_patients[0] == 3


def test_immediately_toxic_first_dose_selects_none():
    res = simulate_3plus3([1.0, 1.0, 1.0], rng=np.random.default_rng(0))
    assert res.mtd is None                   # 3/3 DLT at lowest dose


def test_toxic_top_dose_selects_dose_below():
    res = simulate_3plus3([0.0, 0.0, 1.0], rng=np.random.default_rng(0))
    assert res.mtd == 1                       # escalates to 2, which is toxic
