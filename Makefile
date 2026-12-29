PY ?= python
export PYTHONPATH := src

.PHONY: data run report notebook test lint all

data:
	$(PY) -m prop99.pipeline data

run: data
	$(PY) -m prop99.pipeline run

report:
	$(PY) -m prop99.pipeline report

notebook:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb --ExecutePreprocessor.timeout=600

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

all: run report notebook
