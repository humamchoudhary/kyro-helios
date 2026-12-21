PY := python
VENV := .venv
PIP := $(VENV)/bin/pip

# Outputs:


$(VENV):
	$(PY) -m venv $(VENV)
	$(PIP) install --upgrade pip pip-tools

.PHONY: install install-train install-infer train eval infer clean model version

install: install-train

install-train: $(VENV)
	$(PIP) install -r requirements/train.txt

install-infer: $(VENV)
	$(PIP) install -r requirements/infer.txt


train: $(VENV) install
	clear
	$(PY) scripts/train.py
