PY := python
VENV := .venv
PIP := $(VENV)/bin/pip

# Outputs:


$(VENV):
	$(PY) -m venv $(VENV)
	$(PIP) install --upgrade pip pip-tools


.PHONY: install install-train install-infer prepare-data train test eval infer clean model version notebook-train notebook-init

install: install-train

install-train: $(VENV)
	$(PIP) install -r requirements/train.txt

install-infer: $(VENV)
	$(PIP) install -r requirements/infer.txt


prepare-data: $(VENV)
	$(VENV)/bin/python scripts/prepare_data.py $(ARGS)

# Number of GPUs to use. The model is sharded across them when sharding.shard is true.
NGPU ?= 1

# make train                     (resume: make train ARGS="--resume artifacts/checkpoints/<run>")
# make train NGPU=1              (single GPU)
train: $(VENV) install
	clear
	$(VENV)/bin/torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) scripts/train.py $(ARGS)

# Build the model on the GPU(s), run one forward pass and print a summary
# make model                     (sharded across NGPU GPUs)
# make model NGPU=1              (single GPU)
model: $(VENV)
	$(VENV)/bin/torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) src/helios/models/model.py $(ARGS)

# make infer ARGS='"The history of science" --max-new-tokens 80'
infer: $(VENV)
	$(VENV)/bin/python scripts/infer.py $(ARGS)

test: $(VENV)
	$(VENV)/bin/python -m pytest -q

notebook-train:
	install
	torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) src/helios/models/model.py $(ARGS)

