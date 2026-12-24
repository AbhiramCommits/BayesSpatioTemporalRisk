PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: all real-data real-fit real-readout simulation simulate aggregate baselines bayes checks readout test test-slow lint clean

# The analysis of real crash data.
all: real-data real-fit real-readout

real-data:
	$(PYTHON) scripts/real_build.py

real-fit: real-data
	$(PYTHON) scripts/real_fit.py crash
	$(PYTHON) scripts/real_fit.py injury

real-readout: real-fit
	$(PYTHON) scripts/real_readout.py

# The recovery test on simulated data.
simulation: simulate aggregate baselines bayes checks readout
	@echo "Simulation study complete: reports/simulation_readout.md"

simulate:
	$(PYTHON) scripts/01_simulate.py

aggregate: simulate
	$(PYTHON) scripts/02_aggregate.py

baselines: aggregate
	$(PYTHON) scripts/03_baselines.py

bayes: baselines
	$(PYTHON) scripts/04_fit_bayes.py

checks: bayes
	$(PYTHON) scripts/05_checks.py

readout: checks
	$(PYTHON) scripts/06_readout.py

test:
	$(PYTHON) -m pytest -m "not slow" -q

test-slow:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

# Removes generated data and fits. The downloads in data/real/raw and the committed
# results, figures and reports are kept.
clean:
	rm -f data/*.parquet data/real/*.parquet data/real/*.csv data/real/*.json
	rm -rf data/real/crash data/real/injury
	rm -f artifacts/*.nc artifacts/*.json artifacts/*.csv artifacts/*.parquet
