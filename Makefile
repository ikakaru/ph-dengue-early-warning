PYTHON ?= python3

.PHONY: setup data prepare train forecast evaluate app test all

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/fetch_data.py

prepare: data
	$(PYTHON) -m src.prepare

train: prepare
	$(PYTHON) -m src.train

forecast: train
	$(PYTHON) -m src.forecast

evaluate: forecast
	$(PYTHON) -m src.evaluate

app:
	$(PYTHON) -m streamlit run app.py

test:
	$(PYTHON) -m pytest -q

all: evaluate test
