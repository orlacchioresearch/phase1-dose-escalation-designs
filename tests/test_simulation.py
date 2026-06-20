"""Operating-characteristic summarization tests."""
import math

from three_plus_three import TrialResult
from simulation import operating_characteristics, true_mtd_index


def test_true_mtd_index_is_closest_to_target():
    assert true_mtd_index([0.05, 0.12, 0.25, 0.45], 0.25) == 2
    assert true_mtd_index([0.10, 0.25, 0.45, 0.55], 0.25) == 1


def test_operating_characteristics_pcs_and_distribution():
    probs = [0.05, 0.12, 0.25, 0.45]    # true MTD = dose index 2
    results = [
        TrialResult(mtd=2, n_patients=[3, 3, 6, 0], n_dlts=[0, 0, 1, 0]),
        TrialResult(mtd=2, n_patients=[3, 6, 6, 0], n_dlts=[0, 1, 2, 0]),
        TrialResult(mtd=1, n_patients=[3, 6, 0, 0], n_dlts=[0, 2, 0, 0]),
    ]
    oc = operating_characteristics(results, probs, target=0.25)
    assert oc["true_mtd_dose"] == 3                      # 1-based
    assert math.isclose(oc["pcs"], 2 / 3)
    assert math.isclose(oc["selection_distribution"][2], 2 / 3, abs_tol=1e-3)
    assert math.isclose(oc["selection_distribution"][1], 1 / 3, abs_tol=1e-3)


def test_no_selection_is_counted():
    probs = [0.30, 0.45, 0.55]
    results = [TrialResult(mtd=None, n_patients=[3, 0, 0], n_dlts=[2, 0, 0])]
    oc = operating_characteristics(results, probs, target=0.25)
    assert oc["prob_no_selection"] == 1.0
