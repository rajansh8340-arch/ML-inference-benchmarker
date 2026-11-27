PYTHON ?= python
STREAMLIT ?= streamlit

.PHONY: install test bench-all ui

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -v tests/

bench-all:
	$(PYTHON) run_bench.py --config configs/fp16_baseline.yaml --synthetic-model
	$(PYTHON) run_bench.py --config configs/int8_dynamic.yaml --synthetic-model
	$(PYTHON) run_bench.py --config configs/int4_quantized.yaml --synthetic-model

ui:
	$(STREAMLIT) run app.py
