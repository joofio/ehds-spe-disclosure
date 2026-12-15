# Disclosure risk of hospital benchmarking outputs in an EHDS secure processing environment

Code, frozen methods specification and aggregate results for the manuscript "Repeated benchmarking reports are the main disclosure risk when hospital benchmarking leaves a European Health Data Space secure processing environment".

The ObsCare patient-level data cannot be shared under the data-sharing agreements with the participating hospitals, and no patient-level or synthetic data derived from them are included. Hospitals appear only as H1–H9.

## Contents

| Path | What it is |
| --- | --- |
| `code/results/PREREG_ehds.md`, `PREREG_ehds.sha256` | Methods specification v1.1, frozen by its SHA-256 hash before analysis; every run script checks the hash and refuses to run on a mismatch |
| `methods/` | Working copy of the specification and the S2 proof note |
| `code/DEVIATIONS.md`, `code/results/AMENDMENTS_post_freeze.md` | Deviations and post-freeze amendments, dated |
| `code/spebench/` | Output specifications (S0, S1, S2), integer-programming audit, attacks, synthetic generators, fidelity and decision-transfer evaluation |
| `code/scripts/` | One script per experiment (T0, T1, T1 audit, T2, T3, MIA, R-T1, S2 LP/MILP/witness checks) and `make_paper.py` for tables and figures |
| `code/w0_funnel/` | Post-hoc diagnosis of the funnel false-flag rate (W0), with its aggregate outputs |
| `code/tests/` | Known-answer unit tests (V2) |
| `code/results/tables`, `supplementary`, `paper` | Aggregate results behind the paper's tables, figures and supplement |
| `vendor/peerbench/` | Benchmarking pipeline from the earlier analysis of these data, imported read-only |

## Running

Python 3.12 or later.

```sh
pip install -r requirements.txt
cd code && python -m pytest -q          # unit tests; no data needed
```

The experiments need the ObsCare extract, which is not distributed. With authorised access, place it at `vendor/data/obscare.csv` (path set in `vendor/config/default.yaml`) and run the scripts in `code/scripts/`. Patient-level caches are written only to `~/.cache/obscare-bench`.
