"""Compare 3+3, BOIN, and CRM across dose-toxicity scenarios by simulation.

For each scenario and design, runs many simulated trials and reports the
probability of correctly selecting the MTD (PCS) and other operating
characteristics, then plots PCS by design and scenario.
"""
from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from .three_plus_three import simulate_3plus3
    from .boin import simulate_boin
    from .crm import simulate_crm
    from .simulation import operating_characteristics, run_design
except ImportError:
    from three_plus_three import simulate_3plus3
    from boin import simulate_boin
    from crm import simulate_crm
    from simulation import operating_characteristics, run_design

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

TARGET = 0.25
N_TRIALS = 2000
MAX_N = 30                     # patient budget for BOIN / CRM
SKELETON = [0.05, 0.12, 0.25, 0.40, 0.55]   # CRM skeleton, 5 doses

# Scenarios: true DLT probabilities at five dose levels (true MTD where ~0.25).
SCENARIOS = {
    "MTD at dose 3": [0.05, 0.12, 0.25, 0.45, 0.60],
    "MTD at dose 2": [0.10, 0.25, 0.45, 0.55, 0.70],
    "MTD at dose 4": [0.02, 0.06, 0.12, 0.25, 0.45],
    "All too toxic": [0.30, 0.45, 0.55, 0.65, 0.75],
}


def designs():
    return {
        "3+3": lambda tp, rng: simulate_3plus3(tp, rng),
        "BOIN": lambda tp, rng: simulate_boin(tp, target=TARGET, cohort_size=3,
                                              n_cohorts=MAX_N // 3, rng=rng),
        "CRM": lambda tp, rng: simulate_crm(tp, SKELETON, target=TARGET,
                                            cohort_size=3, n_patients=MAX_N, rng=rng),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    rows = []
    for s_idx, (name, probs) in enumerate(SCENARIOS.items()):
        for design_name, fn in designs().items():
            results = run_design(fn, probs, N_TRIALS, seed=100 + s_idx)
            oc = operating_characteristics(results, probs, TARGET)
            rows.append({"scenario": name, "design": design_name,
                         "true_mtd_dose": oc["true_mtd_dose"],
                         "PCS": round(oc["pcs"], 3),
                         "prob_no_selection": round(oc["prob_no_selection"], 3),
                         "avg_n": round(oc["avg_n_patients"], 1),
                         "pct_at_or_above_mtd": round(oc["pct_at_or_above_mtd"], 1),
                         "observed_dlt_rate": round(oc["observed_dlt_rate"], 3)})

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "operating_characteristics.csv", index=False)

    # PCS comparison plot.
    pivot = summary.pivot(index="scenario", columns="design", values="PCS")
    pivot = pivot[["3+3", "BOIN", "CRM"]]
    ax = pivot.plot(kind="bar", figsize=(9, 5), rot=20,
                    color={"3+3": "#999999", "BOIN": "#1f77b4", "CRM": "#C0392B"})
    ax.set_ylabel("Probability of correct MTD selection (PCS)")
    ax.set_title(f"Design comparison across scenarios (target DLT = {TARGET})")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURES / "pcs_comparison.png", dpi=200)
    plt.close()
    logger.info("Saved PCS comparison to %s", FIGURES / "pcs_comparison.png")

    print(summary.to_string(index=False))
    print("\nMean PCS by design:")
    print(summary.groupby("design")["PCS"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
