# One-command reproduction: tests, validation table, convergence study, figures.
PYTHON ?= python3.11
PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 3
export OPENBLAS_NUM_THREADS ?= 3
export MPLBACKEND ?= Agg

.DEFAULT_GOAL := help
.PHONY: help all install lint test validation convergence elements estimator plate structures gmsh-meshes dolfinx clean

help:  ## List the available targets
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

all: test validation convergence elements estimator plate structures  ## Tests, validation table, convergence study, figures

install:  ## Create .venv and install the package with the dev extras
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "need Python >= 3.11, got " + sys.version.split()[0])'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

lint:  ## Check style with ruff (lint and format)
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

test:  ## Run the test suite
	$(PY) -m pytest -q

validation:  ## Run every analytical benchmark, write results/validation.json
	$(PY) examples/run_validation.py

convergence:  ## Mesh-convergence studies and figures
	$(PY) examples/convergence_study.py

elements:  ## Q9 / QM6: trapezoidal meshes and locking
	$(PY) examples/element_study.py

estimator:  ## Patch recovery and the ZZ error estimator: effectivity indices
	$(PY) examples/error_estimator.py

plate:  ## Plate with a circular hole vs Kirsch
	$(PY) examples/plate_with_hole.py

structures:  ## Truss, frame and cantilever deformed-shape figures
	$(PY) examples/structures.py

dolfinx:  ## Cross-check against DOLFINx (needs Docker, dolfinx/dolfinx:v0.10.0)
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 \
		-v "$(CURDIR)":/work -w /work dolfinx/dolfinx:v0.10.0 \
		bash -c 'PYTHONPATH=/work:$$PYTHONPATH python3 examples/dolfinx_crosscheck.py'

gmsh-meshes:  ## Rewrite tests/meshes/*.msh with Gmsh (needs Docker, dolfinx/dolfinx:v0.10.0)
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -e HOME=/tmp -v "$(CURDIR)":/work \
		-w /work dolfinx/dolfinx:v0.10.0 python3 examples/make_gmsh_meshes.py

clean:  ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
