# Phase I Dose-Escalation Designs

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![Deps](https://img.shields.io/badge/deps-numpy%20%7C%20pandas%20%7C%20matplotlib-informational)](#)
[![Tests](https://github.com/orlacchioresearch/phase1-dose-escalation-designs/actions/workflows/tests.yml/badge.svg)](https://github.com/orlacchioresearch/phase1-dose-escalation-designs/actions/workflows/tests.yml)

Simulation and comparison of three phase I oncology dose-escalation designs —
the rule-based **3+3**, the model-assisted **BOIN**, and the model-based **CRM** —
implemented from scratch in NumPy, with an operating-characteristics study.

> **Scope.** A simulation / teaching project, **not** trial-conduct software. The
> designs are simplified (e.g. the CRM here has no separate
> stop-for-toxicity rule); for real trials use validated tools (`BOIN`, `dfcrm`,
> `trialr`, the MD Anderson software) and a trial statistician.

## What it does

**Designs**
- **3+3 (`src/three_plus_three.py`)** — the classic rule-based escalation.
- **BOIN (`src/boin.py`)** — escalate/de-escalate against boundaries derived from
  the target DLT rate, with Beta(1,1) overdose elimination and isotonic MTD
  selection.
- **CRM (`src/crm.py`)** — the one-parameter empiric model `p = skeleton^exp(β)`
  with a normal prior; the posterior mean of β is obtained by grid integration.

**Operating characteristics (`src/simulation.py`)** Monte-Carlo PCS (probability of correct MTD selection), full dose-selection
distribution, average sample size, fraction treated at/above the MTD, and
observed DLT rate. Isotonic regression (PAVA) and the Beta tail live in
`src/special_functions.py` — no SciPy.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.escalation_analysis    # or: python src/escalation_analysis.py
                                     # -> results/ + figures/pcs_comparison.png

pip install -r requirements-dev.txt && python -m pytest -q   # run the tests
```

## Example results (2000 simulated trials/scenario, target DLT = 0.25)

Probability of correctly selecting the MTD, averaged across four dose-toxicity
scenarios:

| Design | Mean PCS | Typical sample size |
| ------ | -------- | ------------------- |
| 3+3    | 0.39     | ~7–16 (variable)    |
| BOIN   | 0.59     | 30 (fixed budget)   |
| CRM    | 0.73     | 30 (fixed budget)   |

The model-assisted (BOIN) and model-based (CRM) designs select the true MTD far
more often than 3+3 — the well-established result this simulation reproduces. The
3+3 uses fewer patients but more often stops early without selecting a dose.

## Figures

![PCS comparison by design and scenario](figures/pcs_comparison.png)

## Repository structure

```text
├── README.md
├── requirements.txt / requirements-dev.txt   <- pinned dependencies
├── src/
│   ├── three_plus_three.py                    <- 3+3 rules + simulation
│   ├── boin.py                                 <- BOIN boundaries, elimination, MTD
│   ├── crm.py                                  <- CRM empiric model + posterior
│   ├── special_functions.py                    <- isotonic PAVA + Beta tail (no SciPy)
│   ├── simulation.py                           <- operating-characteristics engine
│   └── escalation_analysis.py                  <- scenario comparison + main()
├── tests/                                      <- pytest unit + integration tests
├── figures/                                    <- generated PCS comparison
└── results/                                    <- generated OC tables
```

## Notes & limitations

- PCS treats the dose whose *true* DLT rate is closest to target as "correct";
  under the all-too-toxic scenario, stopping (no selection) is the safe action,
  which the 3+3 does most often.
- The CRM uses a fixed skeleton and a normal prior on β; skeleton choice and
  calibration matter and are not explored here.
- Sample sizes differ by design (3+3 is adaptive in N; BOIN/CRM use a fixed
  budget), so compare PCS together with N and safety, not in isolation.
