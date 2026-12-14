# One-command reproduction: tests, validation table, convergence study, figures.
PYTHON ?= python3.11
PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 3
export OPENBLAS_NUM_THREADS ?= 3
export MPLBACKEND ?= Agg

.PHONY: all install test validation convergence plate structures clean

all: test validation convergence plate structures

install:
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "need Python >= 3.11, got " + sys.version.split()[0])'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

validation:
	$(PY) examples/run_validation.py

convergence:
	$(PY) examples/convergence_study.py

plate:
	$(PY) examples/plate_with_hole.py

structures:
	$(PY) examples/structures.py

clean:
	rm -rf .pytest_cache build *.egg-info
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
