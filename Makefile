PY ?= .venv/bin/python

.PHONY: install data power eda quality analyze sequential segments uplift decision all quick notebook report check clean

install:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.generate_data
	$(PY) -m src.build_dataset

power:
	$(PY) -m src.power

eda:
	$(PY) -m src.eda

quality:
	$(PY) -m src.quality

analyze:
	$(PY) -m src.analyze

sequential:
	$(PY) -m src.sequential

segments:
	$(PY) -m src.segments

uplift:
	$(PY) -m src.uplift

decision:
	$(PY) -m src.decision

all:
	$(PY) -m src.run_all

quick:
	$(PY) -m src.run_all --fast

notebook:
	$(PY) scripts/build_notebook.py

report:
	$(PY) scripts/build_report.py

check:
	$(PY) -m src.selftest

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf data/processed/*.csv data/interim/*.csv reports/*.json reports/*.csv
