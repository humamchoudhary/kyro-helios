PY := python
VENV := .venv
PIP := $(VENV)/bin/pip

# Outputs:


$(VENV):
	$(PY) -m venv $(VENV)
	$(PIP) install --upgrade pip pip-tools


.PHONY: install install-train install-infer prepare-data train test eval infer clean model version

install: install-train

install-train: $(VENV)
	$(PIP) install -r requirements/train.txt

install-infer: $(VENV)
	$(PIP) install -r requirements/infer.txt


prepare-data: $(VENV)
	$(VENV)/bin/python scripts/prepare_data.py $(ARGS)

# make train                     (resume: make train ARGS="--resume artifacts/checkpoints/<run>")
train: $(VENV) install
	clear
	# $(VENV)/bin/python scripts/train.py $(ARGS)
	$(VENV)/bin/torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/train.py $(ARGS)

# make infer ARGS='"The history of science" --max-new-tokens 80'
infer: $(VENV)
	$(VENV)/bin/python scripts/infer.py $(ARGS)

test: $(VENV)
	$(VENV)/bin/python -m pytest -q

