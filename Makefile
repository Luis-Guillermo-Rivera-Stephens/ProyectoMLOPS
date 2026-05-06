# Intérprete Python (activar venv antes o: make mlflow-ui PYTHON=venv/Scripts/python)
PYTHON ?= python

.PHONY: init install lint mlflow-ui miflow-ui mlflow-help

# Alias: typo frecuente "miflow" en lugar de "mlflow"
miflow-ui: mlflow-ui

init:
	python -m venv venv
	venv/Scripts/activate

install:
	$(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -r requirements.txt

lint:
	$(PYTHON) -m pylint --disable=R,C AgrupaciónCSVs.ipynb

MLFLOW_HOST ?= 127.0.0.1
MLFLOW_PORT ?= 5000
MLFLOW_BACKEND ?= file:./mlruns

## Interfaz web para comparar runs, métricas y artefactos (http://127.0.0.1:5000)
mlflow-ui:
	$(PYTHON) -m mlflow ui --backend-store-uri $(MLFLOW_BACKEND) --host $(MLFLOW_HOST) --port $(MLFLOW_PORT)

mlflow-help:
	@echo "make mlflow-ui     - Abre la UI sobre $(MLFLOW_BACKEND) en http://$(MLFLOW_HOST):$(MLFLOW_PORT)"
	@echo "make install       - Instala mlflow y el resto (requirements.txt)"
	@echo "Variables: MLFLOW_BACKEND (default file:./mlruns), MLFLOW_HOST, MLFLOW_PORT, PYTHON"
