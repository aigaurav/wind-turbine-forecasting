PY := .venv/bin/python
PORT ?= 8030

.PHONY: setup data train calibrate figures all serve test docker-build docker-run clean

setup:        ## create venv and install everything
	python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .

data:         ## download the SCADA CSV (4 MB, checksum-verified)
	$(PY) scripts/download_data.py

train:        ## benchmark 5 models, tune RF, multi-horizon models (~7 min on an M2)
	$(PY) scripts/train.py

calibrate:    ## split-conformal 90% intervals (~1 min)
	$(PY) scripts/calibrate.py

figures:      ## README / report figures -> reports/figures
	$(PY) scripts/make_figures.py

all: data train calibrate figures

serve:        ## website + API on http://localhost:$(PORT)
	.venv/bin/uvicorn app.main:app --port $(PORT)

test:
	.venv/bin/pytest

docker-build:
	docker build -t wind-turbine-forecasting .

docker-run:
	docker run --rm -p $(PORT):8030 wind-turbine-forecasting

clean:
	rm -rf models/*.joblib artifacts/* data/processed
