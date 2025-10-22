PYTHON := python3
PIP := pip

.PHONY: install dev test submit clean

install:
	$(PIP) install -r requirements.txt

dev:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

test:
	PYTHONPATH=src pytest -q

submit:
	PYTHONPATH=src $(PYTHON) scripts/make_submission.py --train train.csv --test test.csv --out submission.csv

clean:
	rm -rf __pycache__ .pytest_cache *.egg-info


