PY ?= .venv/bin/python
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib

.PHONY: data splits gates offgrid touchml rq3-images llm figures all test clean

# Report which datasets have human times, and why the others do not.
data:
	$(PY) -m fittsbench.loaders

# Freeze the pre-registered anchor splits. Must run before `make llm`.
splits:
	$(PY) -m fittsbench.splits

# Run every validation gate that can be evaluated from what is on disk.
gates:
	$(PY) -m fittsbench.gates

# Freeze the optional synthetic stress geometry. Refuses to overwrite it.
offgrid:
	$(PY) scripts/make_offgrid.py

# Explicit network fetch for the optional TouchML archive. Not part of `all`.
touchml:
	$(PY) scripts/fetch_touchml.py

# Deterministic vision inputs for RQ3. Contains no human timing values.
rq3-images:
	$(PY) -m fittsbench.rendering

# The only target that calls a model provider. Requires API keys. Costs money.
# Deliberately NOT a dependency of `all`.
llm:
	$(PY) scripts/run_bench.py

# Rebuild predictions.csv and every table and figure from data/ and runs/.
figures:
	$(PY) -m fittsbench.analysis

# Regenerates every reported number. Offline: no API key, no spend.
all: splits gates rq3-images figures

test:
	$(PY) -m pytest -q

# Removes generated output only. runs/ is data and data/ is raw input, so
# neither is reachable from the build.
clean:
	rm -rf results/
