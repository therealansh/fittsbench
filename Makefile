PYTHON ?= .venv/bin/python
export PYTHONDONTWRITEBYTECODE := 1
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib

.PHONY: all reproduce verify test touchml
all: reproduce
reproduce:
	$(PYTHON) scripts/reproduce.py
verify:
	$(PYTHON) scripts/reproduce.py --verify-only
test:
	node web/tests/collector.test.cjs
	$(PYTHON) -m unittest discover -s tests -v
	cd benchmark && PYTHONPATH=. $(abspath $(PYTHON)) -m pytest -q -p no:cacheprovider
	for test in experiments/*/test_runner.py; do $(PYTHON) -m pytest -q -p no:cacheprovider "$$test" || exit 1; done
touchml:
	cd benchmark && PYTHONPATH=. $(abspath $(PYTHON)) scripts/fetch_touchml.py
