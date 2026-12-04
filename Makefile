.PHONY: help sim prepare pools train slates diagnostics studies verify test lint

PYTHON ?= .venv/bin/python
DATASET ?= complete_journey
POOL_TAG ?= main_N200
SEED ?= 13

help:
	@echo "Available targets (override DATASET=instacart|complete_journey, SEED=13):"
	@echo "  sim          Run Section 3 Gaussian-copula Monte Carlo simulation (Fig. 2)"
	@echo "  prepare      Clean Instacart & Complete Journey, build splits, 3 holdout masks, train stats"
	@echo "  train        Train Phase 1 models (BCT, SASRec, Type-then-Item) strictly on train orders"
	@echo "  pools        Build frozen shared candidate pool (N=200) and record per-order ceilings"
	@echo "  slates       Calibrate/tune on disjoint val splits and generate stored slates (L0-L3, 10 methods)"
	@echo "  diagnostics  Run mandatory Appendix C.1 checks (Recall-HR identity, prefix, pool integrity)"
	@echo "  studies      Run Study 1 (RQ1) tables, bootstrap CIs, and Figures 4 & 5"
	@echo "  test         Run unit and contract tests"

sim:
	$(PYTHON) scripts/00_run_simulation.py

prepare:
	$(PYTHON) scripts/01_prepare_data.py --datasets instacart complete_journey

train:
	$(PYTHON) scripts/03_train_models.py --dataset $(DATASET) --seed $(SEED)

pools:
	$(PYTHON) scripts/02_build_candidate_pools.py --dataset $(DATASET) --seed $(SEED)

slates:
	$(PYTHON) scripts/04_generate_slates.py --dataset $(DATASET) --pool-tag $(POOL_TAG) --seed $(SEED)

diagnostics:
	$(PYTHON) scripts/05_run_diagnostics.py --dataset $(DATASET) --pool-tag $(POOL_TAG) --seed $(SEED)

studies:
	$(PYTHON) scripts/06_run_studies.py --dataset $(DATASET) --pool-tag $(POOL_TAG) --seed $(SEED)

verify:
	$(PYTHON) -B scripts/verify_repo.py
	$(PYTHON) -m pytest -q tests

test:
	.venv/bin/pytest -q tests

lint:
	.venv/bin/ruff check src scripts tests
