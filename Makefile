.PHONY: help sim prepare pools train slates diagnostics studies verify test lint

PYTHON ?= .venv/bin/python
export PYTHONPATH := src
DATASET ?= complete_journey
POOL_TAG ?= main_N200
SEED ?= 13

help:
	@echo "Phase 1 targets (override DATASET=instacart|complete_journey|online_retail_ii, POOL_TAG, SEED):"
	@echo "  sim          Run Section 3 Gaussian-copula Monte Carlo simulation (Fig. 2)"
	@echo "  prepare      Prepare Instacart, Complete Journey, and Online Retail II; write splits, masks, train stats"
	@echo "  train        Train Phase 1 models (BCT, SASRec, Type-then-Item) strictly on train orders"
	@echo "  pools        Build frozen N=200 pools and ceilings; refuses to replace existing outputs"
	@echo "  slates       Calibrate/tune on disjoint val splits and generate stored slates (L0-L3, 10 methods)"
	@echo "  diagnostics  Run mandatory Appendix C.1 checks (Recall-HR identity, prefix, pool integrity)"
	@echo "  studies      Run Study 1 (RQ1) tables, bootstrap CIs, and Figures 4 & 5"
	@echo "  test         Run unit and contract tests"
	@echo "  verify       Run repository hygiene and the full test suite"
	@echo "  lint         Run Ruff"

sim:
	$(PYTHON) scripts/00_run_simulation.py

prepare:
	$(PYTHON) scripts/01_prepare_data.py --datasets instacart complete_journey online_retail_ii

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
